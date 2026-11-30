// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

interface IERC20 {
    function balanceOf(address account) external view returns (uint256);
    function transfer(address to, uint256 value) external returns (bool);
    function transferFrom(address from, address to, uint256 value) external returns (bool);
    function approve(address spender, uint256 value) external returns (bool);
}

interface IChainlinkAggregatorV3 {
    function latestRoundData()
        external
        view
        returns (
            uint80 roundId,
            int256 answer,
            uint256 startedAt,
            uint256 updatedAt,
            uint80 answeredInRound
        );
}

interface IUniswapV3Pool {
    function slot0()
        external
        view
        returns (
            uint160 sqrtPriceX96,
            int24 tick,
            uint16 observationIndex,
            uint16 observationCardinality,
            uint16 observationCardinalityNext,
            uint8 feeProtocol,
            bool unlocked
        );
}

interface ISwapRouter {
    struct ExactInputSingleParams {
        address tokenIn;
        address tokenOut;
        uint24 fee;
        address recipient;
        uint256 deadline;
        uint256 amountIn;
        uint256 amountOutMinimum;
        uint160 sqrtPriceLimitX96;
    }

    function exactInputSingle(ExactInputSingleParams calldata params) external payable returns (uint256 amountOut);
}

/**
 * @title FlexLendingVault
 * @notice WETH-collateralized, USD-pegged-FLEX (USDC proxy) lending vault executing
 *         real liquidations through Ethereum Mainnet Uniswap V3 (0.30% pool) on a Hardhat fork.
 */
contract FlexLendingVault {
    address public constant WETH = 0xC02aaA39b223FE8D0A0e5C4F27eAD9083C756Cc2;
    address public constant USDC = 0xA0b86991c6218b36c1d19D4a2e9Eb0cE3606eB48;
    address public constant UNI_V3_POOL_030 = 0x8ad599c3A0ff1De082011EFDDc58f1908eb6e6D8;
    address public constant SWAP_ROUTER = 0xE592427A0AEce92De3Edee1F18E0157C05861564;
    address public constant CHAINLINK_ETH_USD = 0x5f4eC3Df9cbd43714FE2740f5E3616155c5b8419;
    uint24 public constant UNI_FEE_TIER = 3000;

    uint256 private constant BPS = 10_000;
    uint256 private constant SECONDS_PER_YEAR = 365 days;
    uint256 private constant PRICE_SCALE = 1e20; // WETH (1e18) * USD8 (1e8) / 1e20 = USDC (1e6)

    address public immutable owner;
    uint256 private _locked = 1;

    // Governance risk parameters injected from Python Risk Engine
    uint256 public ltvBps;
    uint256 public ltBps;
    uint256 public lbBps;
    uint256 public debtCeilingUsd6;
    uint256 public borrowAprBps;
    bool public enableDynamicCloseFactor;
    uint256 public hfFullLiqThreshold1e18;
    uint256 public fixedCloseFactorBps;

    // Safety guards (oracle freshness & Chainlink-anchored swap slippage floor)
    uint256 public maxOracleStalenessSec;
    uint256 public maxSwapSlippageBps; // 0 = uncapped (for uncapped crash demos)

    // 0 => live Chainlink oracle; >0 => stressed/lagged oracle price in 8 decimals
    uint256 public stressOraclePriceUsd8;

    uint256 public totalDebtUsd6;
    uint256 public totalBadDebtUsd6;

    struct Position {
        uint256 collateralWeth;
        uint256 debtUsdc6;
        uint256 lastAccrual;
    }

    struct LiqPlan {
        uint256 oraclePrice8;
        uint256 repayTarget;
        uint256 wethSeized;
        bool usedFullCloseFactor;
    }

    mapping(address => Position) public positions;

    error OnlyOwner();
    error Reentrancy();
    error InvalidParams();
    error ZeroAmount();
    error NoDebt();
    error InsufficientCollateral(uint256 requested, uint256 available);
    error DebtCeilingExceeded(uint256 newTotalDebt, uint256 ceiling);
    error InitialLtvExceeded(uint256 newDebt, uint256 maxAllowedDebt);
    error PositionHealthy(uint256 hf);
    error InvalidOraclePrice();
    error StaleOraclePrice(uint256 updatedAt, uint256 currentTimestamp);

    event RiskParamsUpdated(
        uint256 ltvBps,
        uint256 ltBps,
        uint256 lbBps,
        uint256 debtCeilingUsd6,
        uint256 borrowAprBps,
        bool enableDynamicCloseFactor
    );
    event SafetyGuardsUpdated(uint256 maxOracleStalenessSec, uint256 maxSwapSlippageBps);
    event StressOracleUpdated(uint256 stressOraclePriceUsd8);
    event DepositedAndBorrowed(address indexed borrower, uint256 wethAdded, uint256 usdcBorrowed);
    event Repaid(address indexed borrower, uint256 usdcRepaid, uint256 remainingDebtUsdc6);
    event Withdrawn(address indexed borrower, uint256 wethWithdrawn, uint256 remainingCollateralWeth);
    event Liquidated(
        address indexed borrower,
        address indexed liquidator,
        uint256 debtRepaidUsdc6,
        uint256 wethSeized,
        uint256 usdcReceived,
        uint256 realizedSlippageBps,
        uint256 badDebtCreatedUsdc6,
        bool usedFullCloseFactor
    );

    modifier onlyOwner() {
        if (msg.sender != owner) revert OnlyOwner();
        _;
    }

    modifier nonReentrant() {
        if (_locked != 1) revert Reentrancy();
        _locked = 2;
        _;
        _locked = 1;
    }

    constructor(
        uint256 _ltvBps,
        uint256 _ltBps,
        uint256 _lbBps,
        uint256 _debtCeilingUsd6,
        uint256 _borrowAprBps,
        bool _enableDynamicCloseFactor,
        uint256 _hfFullLiqThreshold1e18
    ) {
        owner = msg.sender;
        fixedCloseFactorBps = 5000;
        maxOracleStalenessSec = 7200; // 2h safe buffer for Mainnet Chainlink ETH/USD 1h heartbeat
        maxSwapSlippageBps = 0;       // Uncapped by default; enable via setSafetyGuards
        _setRiskParams(
            _ltvBps,
            _ltBps,
            _lbBps,
            _debtCeilingUsd6,
            _borrowAprBps,
            _enableDynamicCloseFactor,
            _hfFullLiqThreshold1e18
        );
    }

    function updateRiskParams(
        uint256 _ltvBps,
        uint256 _ltBps,
        uint256 _lbBps,
        uint256 _debtCeilingUsd6,
        uint256 _borrowAprBps,
        bool _enableDynamicCloseFactor,
        uint256 _hfFullLiqThreshold1e18
    ) external onlyOwner {
        _setRiskParams(
            _ltvBps,
            _ltBps,
            _lbBps,
            _debtCeilingUsd6,
            _borrowAprBps,
            _enableDynamicCloseFactor,
            _hfFullLiqThreshold1e18
        );
    }

    function setSafetyGuards(uint256 _maxOracleStalenessSec, uint256 _maxSwapSlippageBps) external onlyOwner {
        if (_maxSwapSlippageBps >= BPS) revert InvalidParams();
        maxOracleStalenessSec = _maxOracleStalenessSec;
        maxSwapSlippageBps = _maxSwapSlippageBps;
        emit SafetyGuardsUpdated(_maxOracleStalenessSec, _maxSwapSlippageBps);
    }

    function _setRiskParams(
        uint256 _ltvBps,
        uint256 _ltBps,
        uint256 _lbBps,
        uint256 _debtCeilingUsd6,
        uint256 _borrowAprBps,
        bool _enableDynamicCloseFactor,
        uint256 _hfFullLiqThreshold1e18
    ) internal {
        if (_ltvBps == 0 || _ltvBps >= _ltBps || _ltBps >= BPS || _lbBps > 3000) {
            revert InvalidParams();
        }
        ltvBps = _ltvBps;
        ltBps = _ltBps;
        lbBps = _lbBps;
        debtCeilingUsd6 = _debtCeilingUsd6;
        borrowAprBps = _borrowAprBps;
        enableDynamicCloseFactor = _enableDynamicCloseFactor;
        hfFullLiqThreshold1e18 = _hfFullLiqThreshold1e18;
        emit RiskParamsUpdated(
            _ltvBps,
            _ltBps,
            _lbBps,
            _debtCeilingUsd6,
            _borrowAprBps,
            _enableDynamicCloseFactor
        );
    }

    function setStressOraclePrice(uint256 _priceUsd8) external onlyOwner {
        stressOraclePriceUsd8 = _priceUsd8;
        emit StressOracleUpdated(_priceUsd8);
    }

    function getOraclePriceUsd8() public view returns (uint256) {
        if (stressOraclePriceUsd8 > 0) {
            return stressOraclePriceUsd8;
        }
        (uint80 roundId, int256 answer, , uint256 updatedAt, uint80 answeredInRound) =
            IChainlinkAggregatorV3(CHAINLINK_ETH_USD).latestRoundData();
        if (answer <= 0 || updatedAt == 0 || answeredInRound < roundId) {
            revert InvalidOraclePrice();
        }
        if (
            maxOracleStalenessSec > 0 &&
            block.timestamp > updatedAt &&
            (block.timestamp - updatedAt) > maxOracleStalenessSec
        ) {
            revert StaleOraclePrice(updatedAt, block.timestamp);
        }
        return uint256(answer);
    }

    /**
     * @notice Reads Uniswap V3 ETH/USDC (0.30%) spot price in 8 USD decimals.
     * @dev token0 = USDC (6 dec), token1 = WETH (18 dec), so sqrtPriceX96 = sqrt(1e12 / P) * 2^96.
     */
    function getUniswapSpotPriceUsd8() public view returns (uint256) {
        (uint160 sqrtPriceX96, , , , , , ) = IUniswapV3Pool(UNI_V3_POOL_030).slot0();
        uint256 sHi = uint256(sqrtPriceX96) >> 32;
        if (sHi == 0) revert InvalidOraclePrice();
        return (PRICE_SCALE << 128) / (sHi * sHi);
    }

    function accruedDebt(address borrower) public view returns (uint256) {
        Position memory pos = positions[borrower];
        if (pos.debtUsdc6 == 0 || pos.lastAccrual == 0 || block.timestamp <= pos.lastAccrual) {
            return pos.debtUsdc6;
        }
        uint256 dt = block.timestamp - pos.lastAccrual;
        uint256 interest = (pos.debtUsdc6 * borrowAprBps * dt) / (BPS * SECONDS_PER_YEAR);
        return pos.debtUsdc6 + interest;
    }

    function _syncBorrowerInterest(address borrower) internal returns (uint256 newDebt) {
        Position storage pos = positions[borrower];
        newDebt = accruedDebt(borrower);
        if (newDebt > pos.debtUsdc6) {
            totalDebtUsd6 += (newDebt - pos.debtUsdc6);
            pos.debtUsdc6 = newDebt;
        }
        pos.lastAccrual = block.timestamp;
    }

    function healthFactor(address borrower) public view returns (uint256) {
        uint256 debt = accruedDebt(borrower);
        if (debt == 0) return type(uint256).max;
        Position memory pos = positions[borrower];
        uint256 oraclePrice8 = getOraclePriceUsd8();
        uint256 collUsd6 = (pos.collateralWeth * oraclePrice8) / PRICE_SCALE;
        return (collUsd6 * ltBps * 1e18) / (debt * BPS);
    }

    function depositAndBorrow(uint256 wethAmount, uint256 borrowUsdc6) external nonReentrant {
        if (wethAmount == 0 && borrowUsdc6 == 0) revert ZeroAmount();
        uint256 currentDebt = _syncBorrowerInterest(msg.sender);
        Position storage pos = positions[msg.sender];

        if (wethAmount > 0) {
            require(IERC20(WETH).transferFrom(msg.sender, address(this), wethAmount), "WETH_XFER");
            pos.collateralWeth += wethAmount;
        }

        if (borrowUsdc6 > 0) {
            uint256 newTotalDebt = totalDebtUsd6 + borrowUsdc6;
            if (newTotalDebt > debtCeilingUsd6) {
                revert DebtCeilingExceeded(newTotalDebt, debtCeilingUsd6);
            }
            uint256 newDebt = currentDebt + borrowUsdc6;
            uint256 oraclePrice8 = getOraclePriceUsd8();
            uint256 collUsd6 = (pos.collateralWeth * oraclePrice8) / PRICE_SCALE;
            uint256 maxAllowedDebt = (collUsd6 * ltvBps) / BPS;
            if (newDebt > maxAllowedDebt) {
                revert InitialLtvExceeded(newDebt, maxAllowedDebt);
            }
            pos.debtUsdc6 = newDebt;
            totalDebtUsd6 = newTotalDebt;
            require(IERC20(USDC).transfer(msg.sender, borrowUsdc6), "USDC_XFER");
        }

        emit DepositedAndBorrowed(msg.sender, wethAmount, borrowUsdc6);
    }

    function repay(uint256 usdcAmount) external nonReentrant returns (uint256 repaidUsdc6) {
        if (usdcAmount == 0) revert ZeroAmount();
        uint256 debt = _syncBorrowerInterest(msg.sender);
        if (debt == 0) revert NoDebt();

        Position storage pos = positions[msg.sender];
        repaidUsdc6 = usdcAmount > debt ? debt : usdcAmount;
        pos.debtUsdc6 = debt - repaidUsdc6;
        totalDebtUsd6 -= repaidUsdc6;

        require(IERC20(USDC).transferFrom(msg.sender, address(this), repaidUsdc6), "USDC_XFER_FROM");
        emit Repaid(msg.sender, repaidUsdc6, pos.debtUsdc6);
    }

    function withdraw(uint256 wethAmount) external nonReentrant {
        if (wethAmount == 0) revert ZeroAmount();
        _syncBorrowerInterest(msg.sender);
        Position storage pos = positions[msg.sender];
        if (wethAmount > pos.collateralWeth) {
            revert InsufficientCollateral(wethAmount, pos.collateralWeth);
        }

        pos.collateralWeth -= wethAmount;
        if (pos.debtUsdc6 > 0) {
            uint256 oraclePrice8 = getOraclePriceUsd8();
            uint256 collUsd6 = (pos.collateralWeth * oraclePrice8) / PRICE_SCALE;
            uint256 maxAllowedDebt = (collUsd6 * ltvBps) / BPS;
            if (pos.debtUsdc6 > maxAllowedDebt) {
                revert InitialLtvExceeded(pos.debtUsdc6, maxAllowedDebt);
            }
        }

        require(IERC20(WETH).transfer(msg.sender, wethAmount), "WETH_XFER");
        emit Withdrawn(msg.sender, wethAmount, pos.collateralWeth);
    }

    function _computeLiquidationPlan(
        Position storage pos,
        uint256 debt
    ) internal view returns (LiqPlan memory plan) {
        plan.oraclePrice8 = getOraclePriceUsd8();
        uint256 collUsd6 = (pos.collateralWeth * plan.oraclePrice8) / PRICE_SCALE;
        uint256 hf = debt == 0 ? type(uint256).max : (collUsd6 * ltBps * 1e18) / (debt * BPS);
        if (hf >= 1e18) revert PositionHealthy(hf);

        plan.usedFullCloseFactor = enableDynamicCloseFactor && (hf < hfFullLiqThreshold1e18);
        uint256 cfBps = plan.usedFullCloseFactor ? BPS : fixedCloseFactorBps;
        plan.repayTarget = (debt * cfBps) / BPS;

        uint256 maxSeizeWeth = (plan.repayTarget * (BPS + lbBps) * PRICE_SCALE) / (BPS * plan.oraclePrice8);
        plan.wethSeized = maxSeizeWeth > pos.collateralWeth ? pos.collateralWeth : maxSeizeWeth;
    }

    function _swapWethOnUniV3(
        uint256 wethAmount,
        uint256 oraclePrice8,
        uint256 callerMinUsdcOut
    ) internal returns (uint256 usdcReceived, uint256 expectedSpotUsdc6) {
        uint256 preSwapSpotUsd8 = getUniswapSpotPriceUsd8();
        expectedSpotUsdc6 = (wethAmount * preSwapSpotUsd8) / PRICE_SCALE;
        if (wethAmount == 0) {
            return (0, expectedSpotUsdc6);
        }
        uint256 guardMinOut = maxSwapSlippageBps > 0
            ? (((wethAmount * oraclePrice8) / PRICE_SCALE) * (BPS - maxSwapSlippageBps)) / BPS
            : 0;
        uint256 effectiveMinOut = callerMinUsdcOut > guardMinOut ? callerMinUsdcOut : guardMinOut;

        require(IERC20(WETH).approve(SWAP_ROUTER, wethAmount), "WETH_APPROVE");
        usdcReceived = ISwapRouter(SWAP_ROUTER).exactInputSingle(
            ISwapRouter.ExactInputSingleParams({
                tokenIn: WETH,
                tokenOut: USDC,
                fee: UNI_FEE_TIER,
                recipient: address(this),
                deadline: block.timestamp,
                amountIn: wethAmount,
                amountOutMinimum: effectiveMinOut,
                sqrtPriceLimitX96: 0
            })
        );
    }

    function _liquidate(address borrower, uint256 minUsdcOut)
        internal
        returns (
            uint256 debtRepaid,
            uint256 wethSeized,
            uint256 usdcReceived,
            uint256 realizedSlippageBps,
            uint256 badDebtCreated,
            bool usedFullCloseFactor
        )
    {
        uint256 debt = _syncBorrowerInterest(borrower);
        Position storage pos = positions[borrower];
        LiqPlan memory plan = _computeLiquidationPlan(pos, debt);
        wethSeized = plan.wethSeized;
        usedFullCloseFactor = plan.usedFullCloseFactor;
        pos.collateralWeth -= wethSeized;

        uint256 expectedSpotUsdc6;
        (usdcReceived, expectedSpotUsdc6) = _swapWethOnUniV3(wethSeized, plan.oraclePrice8, minUsdcOut);

        if (expectedSpotUsdc6 > 0 && usdcReceived < expectedSpotUsdc6) {
            realizedSlippageBps = ((expectedSpotUsdc6 - usdcReceived) * BPS) / expectedSpotUsdc6;
        }

        if (usdcReceived >= plan.repayTarget) {
            debtRepaid = plan.repayTarget;
            pos.debtUsdc6 = debt - debtRepaid;
            totalDebtUsd6 -= debtRepaid;
            uint256 liqProfit = usdcReceived - debtRepaid;
            if (liqProfit > 0) {
                require(IERC20(USDC).transfer(msg.sender, liqProfit), "LIQ_PROFIT_XFER");
            }
        } else {
            debtRepaid = usdcReceived < debt ? usdcReceived : debt;
            pos.debtUsdc6 = debt - debtRepaid;
            totalDebtUsd6 -= debtRepaid;
        }

        if (pos.collateralWeth == 0 && pos.debtUsdc6 > 0) {
            badDebtCreated = pos.debtUsdc6;
            totalBadDebtUsd6 += badDebtCreated;
            totalDebtUsd6 -= badDebtCreated;
            pos.debtUsdc6 = 0;
        }

        emit Liquidated(
            borrower,
            msg.sender,
            debtRepaid,
            wethSeized,
            usdcReceived,
            realizedSlippageBps,
            badDebtCreated,
            usedFullCloseFactor
        );
    }

    function liquidate(address borrower)
        external
        nonReentrant
        returns (
            uint256 debtRepaid,
            uint256 wethSeized,
            uint256 usdcReceived,
            uint256 realizedSlippageBps,
            uint256 badDebtCreated,
            bool usedFullCloseFactor
        )
    {
        return _liquidate(borrower, 0);
    }

    function liquidateWithMinOut(address borrower, uint256 minUsdcOut)
        external
        nonReentrant
        returns (
            uint256 debtRepaid,
            uint256 wethSeized,
            uint256 usdcReceived,
            uint256 realizedSlippageBps,
            uint256 badDebtCreated,
            bool usedFullCloseFactor
        )
    {
        return _liquidate(borrower, minUsdcOut);
    }
}
