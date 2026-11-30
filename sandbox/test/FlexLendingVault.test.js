const assert = require("node:assert/strict");
const { ethers, network } = require("hardhat");

const WETH_ADDR = "0xC02aaA39b223FE8D0A0e5C4F27eAD9083C756Cc2";
const USDC_ADDR = "0xA0b86991c6218b36c1d19D4a2e9Eb0cE3606eB48";
const SWAP_ROUTER_ADDR = "0xE592427A0AEce92De3Edee1F18E0157C05861564";

const ERC20_ABI = [
  "function balanceOf(address) view returns (uint256)",
  "function approve(address,uint256) returns (bool)",
  "function transfer(address,uint256) returns (bool)",
];
const WETH_ABI = [...ERC20_ABI, "function deposit() payable"];
const ROUTER_ABI = [
  "function exactInputSingle((address tokenIn, address tokenOut, uint24 fee, address recipient, uint256 deadline, uint256 amountIn, uint256 amountOutMinimum, uint160 sqrtPriceLimitX96)) payable returns (uint256 amountOut)",
];

async function expectRevert(txPromise, expectedFragment) {
  let failed = false;
  try {
    const tx = await txPromise;
    if (tx && typeof tx.wait === "function") {
      await tx.wait();
    }
  } catch (err) {
    failed = true;
    if (expectedFragment) {
      const msg = String(err?.message || err || "");
      assert.ok(
        msg.includes(expectedFragment),
        `Expected revert containing '${expectedFragment}', got: ${msg}`
      );
    }
  }
  assert.ok(failed, `Expected transaction to revert (${expectedFragment || "any"})`);
}

async function setUsdcBalance(usdc, targetAddress, amount6) {
  const candidateSlots = [9, 0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11];
  const encodedValue = ethers.zeroPadValue(ethers.toBeHex(amount6), 32);
  for (const slot of candidateSlots) {
    const index = ethers.keccak256(
      ethers.AbiCoder.defaultAbiCoder().encode(["address", "uint256"], [targetAddress, slot])
    );
    const prev = await network.provider.send("eth_getStorageAt", [USDC_ADDR, index, "latest"]);
    await network.provider.send("hardhat_setStorageAt", [USDC_ADDR, index, encodedValue]);
    const bal = await usdc.balanceOf(targetAddress);
    if (bal >= amount6) return;
    await network.provider.send("hardhat_setStorageAt", [USDC_ADDR, index, prev]);
  }
  throw new Error("Could not locate USDC balance storage slot on forked network");
}

async function fundWeth(signer, ethFloat) {
  const amountWei = ethers.parseEther(ethFloat.toFixed(6));
  const curBal = await ethers.provider.getBalance(signer.address);
  const needed = amountWei + ethers.parseEther("5");
  if (curBal < needed) {
    await network.provider.send("hardhat_setBalance", [
      signer.address,
      ethers.toBeHex(needed + ethers.parseEther("10")),
    ]);
  }
  const weth = new ethers.Contract(WETH_ADDR, WETH_ABI, signer);
  await (await weth.deposit({ value: amountWei })).wait();
  return amountWei;
}

async function crashPool(vault, whale, dropFrac) {
  const initialSpot8 = await vault.getUniswapSpotPriceUsd8();
  const targetSpot8 = (initialSpot8 * BigInt(Math.round((1 - dropFrac) * 10000))) / 10000n;
  const router = new ethers.Contract(SWAP_ROUTER_ADDR, ROUTER_ABI, whale);
  const weth = new ethers.Contract(WETH_ADDR, WETH_ABI, whale);
  await fundWeth(whale, 45000);
  await (await weth.approve(SWAP_ROUTER_ADDR, ethers.MaxUint256)).wait();

  for (let i = 0; i < 10; i++) {
    const curSpot8 = await vault.getUniswapSpotPriceUsd8();
    if (curSpot8 <= targetSpot8) break;
    const remFrac = Number(curSpot8 - targetSpot8) / Number(curSpot8);
    const chunkEth = Math.min(8000, Math.max(400, Math.round(remFrac * 35000)));
    const latestBlock = await ethers.provider.getBlock("latest");
    await (
      await router.exactInputSingle({
        tokenIn: WETH_ADDR,
        tokenOut: USDC_ADDR,
        fee: 3000,
        recipient: whale.address,
        deadline: latestBlock.timestamp + 600,
        amountIn: ethers.parseEther(String(chunkEth)),
        amountOutMinimum: 0,
        sqrtPriceLimitX96: 0,
      })
    ).wait();
  }
}

describe("FlexLendingVault Mainnet Fork Security & Lifecycle", function () {
  let hasFork = false;
  let owner;
  let borrower;
  let liquidator;
  let whale;
  let usdc;
  let weth;
  let vault;
  let snapId;

  before(async function () {
    const code = await ethers.provider.getCode(CHAINLINK_ADDR_OR_CHECK());
    if (code === "0x") {
      this.skip();
      return;
    }
    hasFork = true;
    [owner, borrower, liquidator, whale] = await ethers.getSigners();
    usdc = new ethers.Contract(USDC_ADDR, ERC20_ABI, owner);
    weth = new ethers.Contract(WETH_ADDR, WETH_ABI, owner);

    const VaultFactory = await ethers.getContractFactory("FlexLendingVault");
    vault = await VaultFactory.connect(owner).deploy(
      7200, // 72% LTV
      8500, // 85% LT
      600,  // 6% LB
      10_000_000n * 1_000_000n,
      500,  // 5% APR
      true,
      ethers.parseEther("0.95")
    );
    await vault.waitForDeployment();
    await setUsdcBalance(usdc, await vault.getAddress(), 50_000_000n * 1_000_000n);
  });

  function CHAINLINK_ADDR_OR_CHECK() {
    return "0x5f4eC3Df9cbd43714FE2740f5E3616155c5b8419";
  }

  beforeEach(async function () {
    if (!hasFork) this.skip();
    snapId = await network.provider.send("evm_snapshot");
  });

  afterEach(async function () {
    if (hasFork && snapId) {
      await network.provider.send("evm_revert", [snapId]);
    }
  });

  it("supports repay() with partial and MaxUint256 cap after 7-day interest accrual", async function () {
    const vaultAddr = await vault.getAddress();
    const oracleUsd = Number(await vault.getOraclePriceUsd8()) / 1e8;
    const debtUsd = 100_000;
    const collEth = (debtUsd / (0.72 * oracleUsd)) * 1.1;
    const wethWei = await fundWeth(borrower, collEth);

    await (await weth.connect(borrower).approve(vaultAddr, wethWei)).wait();
    await (await vault.connect(borrower).depositAndBorrow(wethWei, BigInt(debtUsd * 1e6))).wait();

    // Advance 7 days to accrue borrow APR and verify staleness does NOT block repay()
    await network.provider.send("evm_increaseTime", [7 * 86400]);
    await network.provider.send("evm_mine");

    const accrued = await vault.accruedDebt(borrower.address);
    assert.ok(accrued > BigInt(debtUsd * 1e6), "Debt must accrue interest over 7 days");

    await setUsdcBalance(usdc, borrower.address, 500_000n * 1_000_000n);
    await (await usdc.connect(borrower).approve(vaultAddr, ethers.MaxUint256)).wait();

    // Partial repay
    const partial = 40_000n * 1_000_000n;
    await (await vault.connect(borrower).repay(partial)).wait();
    const posAfterPartial = await vault.positions(borrower.address);
    assert.ok(posAfterPartial.debtUsdc6 < accrued && posAfterPartial.debtUsdc6 > 0n);

    // Full repay capped by MaxUint256
    await (await vault.connect(borrower).repay(ethers.MaxUint256)).wait();
    const posAfterFull = await vault.positions(borrower.address);
    assert.equal(posAfterFull.debtUsdc6, 0n);
    assert.equal(await vault.totalDebtUsd6(), 0n);

    // Repay with zero debt reverts NoDebt
    await expectRevert(vault.connect(borrower).repay(1_000_000n), "NoDebt");
  });

  it("enforces strict LTV on withdraw() when indebted, and allows full withdraw when debt-free even if oracle is stale", async function () {
    const vaultAddr = await vault.getAddress();
    const oracleUsd = Number(await vault.getOraclePriceUsd8()) / 1e8;
    const debtUsd = 72_000;
    const collEth = (debtUsd / (0.72 * oracleUsd)) * 1.5; // Plenty of headroom
    const wethWei = await fundWeth(borrower, collEth);

    await (await weth.connect(borrower).approve(vaultAddr, wethWei)).wait();
    await (await vault.connect(borrower).depositAndBorrow(wethWei, BigInt(debtUsd * 1e6))).wait();

    // Small valid withdraw within 72% LTV
    const smallWithdraw = wethWei / 10n;
    await (await vault.connect(borrower).withdraw(smallWithdraw)).wait();

    // Excessive withdraw violating LTV (even if still below LT=85%) must revert InitialLtvExceeded
    const excessiveWithdraw = wethWei / 2n;
    await expectRevert(vault.connect(borrower).withdraw(excessiveWithdraw), "InitialLtvExceeded");

    // Repay full debt, make oracle stale (> 2h), and verify debt-free borrower can still withdraw 100%
    await setUsdcBalance(usdc, borrower.address, 200_000n * 1_000_000n);
    await (await usdc.connect(borrower).approve(vaultAddr, ethers.MaxUint256)).wait();
    await (await vault.connect(borrower).repay(ethers.MaxUint256)).wait();

    await network.provider.send("evm_increaseTime", [3 * 3600]);
    await network.provider.send("evm_mine");

    const posBefore = await vault.positions(borrower.address);
    await (await vault.connect(borrower).withdraw(posBefore.collateralWeth)).wait();
    const posAfter = await vault.positions(borrower.address);
    assert.equal(posAfter.collateralWeth, 0n);
  });

  it("reverts StaleOraclePrice when Chainlink feed exceeds maxOracleStalenessSec, unless stressOraclePrice is set", async function () {
    const stalenessSec = await vault.maxOracleStalenessSec();
    await network.provider.send("evm_increaseTime", [Number(stalenessSec) + 300]);
    await network.provider.send("evm_mine");

    await expectRevert(vault.getOraclePriceUsd8(), "StaleOraclePrice");

    await (await vault.connect(owner).setStressOraclePrice(2000n * 10n ** 8n)).wait();
    const stressed = await vault.getOraclePriceUsd8();
    assert.equal(stressed, 2000n * 10n ** 8n);
  });

  it("enforces Chainlink-anchored slippage guard and liquidateWithMinOut against severe pool impact", async function () {
    const VaultFactory = await ethers.getContractFactory("FlexLendingVault");
    const vaultUnsafe = await VaultFactory.connect(owner).deploy(
      8200,
      8600,
      1000,
      30_000_000n * 1_000_000n,
      500,
      true,
      ethers.parseEther("0.95")
    );
    await vaultUnsafe.waitForDeployment();
    const vAddr = await vaultUnsafe.getAddress();
    await setUsdcBalance(usdc, vAddr, 50_000_000n * 1_000_000n);

    const oracle8 = await vaultUnsafe.getOraclePriceUsd8();
    const oracleUsd = Number(oracle8) / 1e8;
    const debtUsd = 18_000_000;
    const collEth = (debtUsd / (0.82 * oracleUsd)) * 1.005;
    const wethWei = await fundWeth(borrower, collEth);

    await (await weth.connect(borrower).approve(vAddr, wethWei)).wait();
    await (await vaultUnsafe.connect(borrower).depositAndBorrow(wethWei, BigInt(debtUsd * 1e6))).wait();

    await crashPool(vaultUnsafe, whale, 0.23);
    const crashedSpot8 = await vaultUnsafe.getUniswapSpotPriceUsd8();
    await (await vaultUnsafe.connect(owner).setStressOraclePrice(crashedSpot8)).wait();

    // 1. With maxSwapSlippageBps = 500 (5% max slippage vs Chainlink), huge dump must revert
    await (await vaultUnsafe.connect(owner).setSafetyGuards(7200, 500)).wait();
    await expectRevert(vaultUnsafe.connect(liquidator).liquidate(borrower.address));

    // 2. Clear guard, test explicit liquidateWithMinOut with unrealistically high minUsdcOut
    await (await vaultUnsafe.connect(owner).setSafetyGuards(7200, 0)).wait();
    await expectRevert(
      vaultUnsafe.connect(liquidator).liquidateWithMinOut(borrower.address, 25_000_000n * 1_000_000n)
    );

    // 3. Uncapped liquidate() succeeds and surfaces Bad Debt from real Uniswap V3 depth exhaustion
    await (await vaultUnsafe.connect(liquidator).liquidate(borrower.address)).wait();
    const badDebt = await vaultUnsafe.totalBadDebtUsd6();
    assert.ok(badDebt > 0n, "Uncapped over-ceiling liquidation should produce real bad debt");
  });

  it("restricts admin functions to owner and validates safety guard bounds", async function () {
    await expectRevert(vault.connect(borrower).setSafetyGuards(3600, 500), "OnlyOwner");
    await expectRevert(vault.connect(borrower).setStressOraclePrice(1500n * 10n ** 8n), "OnlyOwner");
    await expectRevert(vault.connect(owner).setSafetyGuards(3600, 10000), "InvalidParams");
  });
});
