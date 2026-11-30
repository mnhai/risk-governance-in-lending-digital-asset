const fs = require("fs");
const path = require("path");
const { ethers, network } = require("hardhat");

const WETH_ADDR = "0xC02aaA39b223FE8D0A0e5C4F27eAD9083C756Cc2";
const USDC_ADDR = "0xA0b86991c6218b36c1d19D4a2e9Eb0cE3606eB48";
const SWAP_ROUTER_ADDR = "0xE592427A0AEce92De3Edee1F18E0157C05861564";

const ERC20_ABI = [
  "function balanceOf(address) view returns (uint256)",
  "function approve(address,uint256) returns (bool)",
  "function transfer(address,uint256) returns (bool)",
];
const WETH_ABI = [
  ...ERC20_ABI,
  "function deposit() payable",
];
const ROUTER_ABI = [
  "function exactInputSingle((address tokenIn, address tokenOut, uint24 fee, address recipient, uint256 deadline, uint256 amountIn, uint256 amountOutMinimum, uint160 sqrtPriceLimitX96)) payable returns (uint256 amountOut)",
];

function loadRiskParams() {
  const paramsFile = path.resolve(__dirname, "../last_params.json");
  if (fs.existsSync(paramsFile)) {
    return JSON.parse(fs.readFileSync(paramsFile, "utf8"));
  }
  return {
    source: "default_fallback",
    eth_spot_usd: 2650.0,
    oracle_price_usd: 2650.0,
    borrow_apr: 0.05,
    hf_full_liquidation_threshold: 0.95,
    baseline: {
      ltv: 0.73,
      lt: 0.85,
      lb: 0.04,
      debt_ceiling_usd: 14_000_000,
    },
    haircut_50: {
      ltv: 0.73,
      lt: 0.85,
      lb: 0.04,
      debt_ceiling_usd: 8_800_000,
    },
    quoter_curve: { notional_usd: [], slippage: [] },
  };
}

function interpQuoterSlippage(notionalUsd, curve) {
  const xs = curve?.notional_usd || [];
  const ys = curve?.slippage || [];
  if (xs.length < 2 || ys.length !== xs.length) return null;
  if (notionalUsd <= 0) return 0;
  const xp = xs[0] > 0 ? [0, ...xs] : xs;
  const fp = xs[0] > 0 ? [0, ...ys] : ys;
  if (notionalUsd >= xp[xp.length - 1]) return fp[fp.length - 1];
  for (let i = 1; i < xp.length; i++) {
    if (notionalUsd <= xp[i]) {
      const t = (notionalUsd - xp[i - 1]) / Math.max(xp[i] - xp[i - 1], 1e-9);
      return fp[i - 1] + t * (fp[i] - fp[i - 1]);
    }
  }
  return fp[fp.length - 1];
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
    if (bal >= amount6) {
      return;
    }
    await network.provider.send("hardhat_setStorageAt", [USDC_ADDR, index, prev]);
  }
  throw new Error("Could not find USDC balance storage slot on forked network");
}

async function fundWeth(signer, ethFloat) {
  const amountWei = ethers.parseEther(ethFloat.toFixed(6));
  const currentBal = await ethers.provider.getBalance(signer.address);
  const needed = amountWei + ethers.parseEther("5");
  if (currentBal < needed) {
    await network.provider.send("hardhat_setBalance", [
      signer.address,
      ethers.toBeHex(needed + ethers.parseEther("10")),
    ]);
  }
  const weth = new ethers.Contract(WETH_ADDR, WETH_ABI, signer);
  await (await weth.deposit({ value: amountWei })).wait();
  return amountWei;
}

async function crashUniswapPool(vault, whaleSigner, targetDropFrac) {
  const initialSpot8 = await vault.getUniswapSpotPriceUsd8();
  const targetSpot8 = (initialSpot8 * BigInt(Math.round((1 - targetDropFrac) * 10000))) / 10000n;
  const router = new ethers.Contract(SWAP_ROUTER_ADDR, ROUTER_ABI, whaleSigner);
  const weth = new ethers.Contract(WETH_ADDR, WETH_ABI, whaleSigner);

  await fundWeth(whaleSigner, 45000);
  await (await weth.approve(SWAP_ROUTER_ADDR, ethers.MaxUint256)).wait();

  let totalSoldEth = 0;
  for (let step = 0; step < 16; step++) {
    const curSpot8 = await vault.getUniswapSpotPriceUsd8();
    if (curSpot8 <= targetSpot8) break;
    const remainingFrac = Number(curSpot8 - targetSpot8) / Number(curSpot8);
    // Sell ETH calibrated to pool depth (~150-3,000 ETH per chunk) to converge without overshooting
    const chunkEth = Math.min(3000, Math.max(150, Math.round(remainingFrac * 22000)));
    const amountIn = ethers.parseEther(String(chunkEth));
    const latestBlock = await ethers.provider.getBlock("latest");
    await (
      await router.exactInputSingle({
        tokenIn: WETH_ADDR,
        tokenOut: USDC_ADDR,
        fee: 3000,
        recipient: whaleSigner.address,
        deadline: latestBlock.timestamp + 600,
        amountIn,
        amountOutMinimum: 0,
        sqrtPriceLimitX96: 0,
      })
    ).wait();
    totalSoldEth += chunkEth;
  }
  const finalSpot8 = await vault.getUniswapSpotPriceUsd8();
  return { initialSpot8, finalSpot8, totalSoldEth };
}

async function runScenario({
  label,
  vault,
  usdc,
  weth,
  owner,
  borrowers,
  liquidator,
  whale,
  ltv,
  lt,
  lb,
  debtCeilingUsd,
  targetPortfolioUtilization,
  oracleShockPct,
  quoterCurve,
}) {
  await (
    await vault
      .connect(owner)
      .updateRiskParams(
        Math.round(ltv * 10000),
        Math.round(lt * 10000),
        Math.round(lb * 10000),
        BigInt(Math.round(debtCeilingUsd * 1e6)),
        500,
        true,
        ethers.parseEther("0.95")
      )
  ).wait();

  const oracle8 = await vault.getOraclePriceUsd8();
  const oracleUsd = Number(oracle8) / 1e8;
  const totalTargetDebtUsd = debtCeilingUsd * targetPortfolioUtilization;
  // Heterogeneous utilization matching Python [0.80, 1.00] distribution (identical across Scenario A & B)
  const weights = [0.06, 0.09, 0.18, 0.27, 0.40];
  const utilizations = [0.99, 0.93, 0.88, 0.84, 0.82];

  let initialDebtTotal6 = 0n;
  for (let i = 0; i < borrowers.length; i++) {
    const b = borrowers[i];
    const debtUsd = totalTargetDebtUsd * weights[i];
    const debt6 = BigInt(Math.floor(debtUsd * 1e6));
    const effectiveLtv = ltv * utilizations[i];
    const collEth = (debtUsd / (effectiveLtv * oracleUsd)) * 1.002; // slight rounding margin
    const wethWei = await fundWeth(b, collEth);
    await (await weth.connect(b).approve(await vault.getAddress(), wethWei)).wait();
    await (await vault.connect(b).depositAndBorrow(wethWei, debt6)).wait();
    initialDebtTotal6 += debt6;
  }

  // Advance 7 days to accrue Borrow APR interest
  await network.provider.send("evm_increaseTime", [7 * 86400]);
  await network.provider.send("evm_mine");

  // Crash real Uniswap V3 ETH/USDC pool on fork and sync stressed oracle price
  const crashRes = await crashUniswapPool(vault, whale, oracleShockPct);
  const stressedOracle8 = (oracle8 * BigInt(Math.round((1 - oracleShockPct) * 10000))) / 10000n;
  await (await vault.connect(owner).setStressOraclePrice(stressedOracle8)).wait();

  let totalWethSeizedWei = 0n;
  let totalUsdcReceived6 = 0n;
  let totalExpectedSpot6 = 0n;
  let totalGasUsed = 0n;
  let liqCount = 0;
  let fullCfCount = 0;

  for (const b of borrowers) {
    const hf = await vault.healthFactor(b.address);
    if (hf >= ethers.parseEther("1.0")) continue;
    const spotPre8 = await vault.getUniswapSpotPriceUsd8();
    const pos = await vault.positions(b.address);
    const tx = await vault.connect(liquidator).liquidate(b.address);
    const receipt = await tx.wait();
    totalGasUsed += receipt.gasUsed;

    for (const log of receipt.logs) {
      if (log.address.toLowerCase() !== (await vault.getAddress()).toLowerCase()) continue;
      const parsed = vault.interface.parseLog(log);
      if (parsed && parsed.name === "Liquidated") {
        liqCount++;
        const wethSeized = parsed.args.wethSeized;
        const usdcReceived = parsed.args.usdcReceived;
        if (parsed.args.usedFullCloseFactor) fullCfCount++;
        totalWethSeizedWei += wethSeized;
        totalUsdcReceived6 += usdcReceived;
        totalExpectedSpot6 += (wethSeized * spotPre8) / 10n ** 20n;
      }
    }
  }

  const badDebt6 = await vault.totalBadDebtUsd6();
  const realizedSlip =
    totalExpectedSpot6 > 0n && totalUsdcReceived6 < totalExpectedSpot6
      ? Number(totalExpectedSpot6 - totalUsdcReceived6) / Number(totalExpectedSpot6)
      : 0;
  const totalNotionalUsd = Number(totalExpectedSpot6) / 1e6;
  const predictedQuoterSlip = interpQuoterSlippage(totalNotionalUsd, quoterCurve);
  const badDebtUsd = Number(badDebt6) / 1e6;
  const initDebtUsd = Number(initialDebtTotal6) / 1e6;

  return {
    label,
    ltv,
    lt,
    lb,
    debtCeilingUsd,
    initDebtUsd,
    crashFromUsd: Number(crashRes.initialSpot8) / 1e8,
    crashToUsd: Number(crashRes.finalSpot8) / 1e8,
    liqCount,
    fullCfCount,
    totalWethSeizedEth: Number(ethers.formatEther(totalWethSeizedWei)),
    totalNotionalUsd,
    realizedSlip,
    predictedQuoterSlip,
    badDebtUsd,
    badDebtPct: initDebtUsd > 0 ? badDebtUsd / initDebtUsd : 0,
    totalGasUsed: Number(totalGasUsed),
  };
}

async function main() {
  const params = loadRiskParams();
  const signers = await ethers.getSigners();
  const [owner, liquidator, whale, ...rest] = signers;
  const borrowers = rest.slice(0, 5);

  const blockNum = await ethers.provider.getBlockNumber();
  const usdc = new ethers.Contract(USDC_ADDR, ERC20_ABI, owner);
  const weth = new ethers.Contract(WETH_ADDR, WETH_ABI, owner);

  const rec = params.haircut_50 || params.baseline;
  const baseCeiling = Number(rec.debt_ceiling_usd || 8_800_000);

  const VaultFactory = await ethers.getContractFactory("FlexLendingVault");
  const vault = await VaultFactory.connect(owner).deploy(
    Math.round(rec.ltv * 10000),
    Math.round(rec.lt * 10000),
    Math.round(rec.lb * 10000),
    BigInt(Math.round(baseCeiling * 1e6)),
    Math.round((params.borrow_apr || 0.05) * 10000),
    true,
    ethers.parseEther(String(params.hf_full_liquidation_threshold || 0.95))
  );
  await vault.waitForDeployment();
  const vaultAddr = await vault.getAddress();

  // Fund vault with ample USDC test liquidity for both Scenario A and 2.2x over-ceiling Scenario B
  const testVaultUsdc = BigInt(Math.max(200_000_000, Math.ceil(baseCeiling * 3.0))) * 1_000_000n;
  await setUsdcBalance(usdc, vaultAddr, testVaultUsdc);

  const liveOracleUsd = Number(await vault.getOraclePriceUsd8()) / 1e8;
  const liveUniSpotUsd = Number(await vault.getUniswapSpotPriceUsd8()) / 1e8;
  console.log("=========================================================================");
  console.log(" AETHER HARDHAT MAINNET FORK SANDBOX · CLOSED-LOOP EVM VALIDATION");
  console.log("=========================================================================");
  console.log(`Fork Block         : #${blockNum.toLocaleString()}`);
  console.log(`Chainlink ETH/USD  : $${liveOracleUsd.toFixed(2)}`);
  console.log(`Uniswap V3 Spot    : $${liveUniSpotUsd.toFixed(2)} (Pool 0x8ad5... 0.30%)`);
  console.log(`Param Source       : ${params.source}`);
  console.log(`Vault Deployed     : ${vaultAddr}`);

  // 1. Verify on-chain Debt Ceiling Guard reverts when exceeding ceiling
  const testBorrower = borrowers[0];
  const overDebt6 = BigInt(Math.round((baseCeiling + 1000) * 1e6));
  const overEthNeeded = ((baseCeiling + 1000) / (rec.ltv * liveOracleUsd)) * 1.05;
  const overWethWei = await fundWeth(testBorrower, overEthNeeded);
  await (await weth.connect(testBorrower).approve(vaultAddr, overWethWei)).wait();
  let ceilingGuardPassed = false;
  try {
    await (await vault.connect(testBorrower).depositAndBorrow(overWethWei, overDebt6)).wait();
  } catch (err) {
    if (String(err.message || err).includes("DebtCeilingExceeded")) {
      ceilingGuardPassed = true;
    }
  }
  console.log(`Debt Ceiling Guard : ${ceilingGuardPassed ? "PASS (Reverted DebtCeilingExceeded)" : "CHECK_FAILED"}`);

  // Snapshot clean state right before scenarios
  const cleanSnapId = await network.provider.send("evm_snapshot");

  // Scenario A: App-recommended safe operating parameters under -22% shock
  const resA = await runScenario({
    label: "A · App Recommended (Safe)",
    vault,
    usdc,
    weth,
    owner,
    borrowers,
    liquidator,
    whale,
    ltv: rec.ltv,
    lt: rec.lt,
    lb: rec.lb,
    debtCeilingUsd: baseCeiling,
    targetPortfolioUtilization: 0.95,
    oracleShockPct: 0.22,
    quoterCurve: params.quoter_curve,
  });

  await network.provider.send("evm_revert", [cleanSnapId]);

  // Scenario B: Aggressive over-leverage (LTV 82%, LT 86%, LB 10%, 2.2x Debt Ceiling) under same -22% shock
  const resB = await runScenario({
    label: "B · Aggressive Over-Ceiling (2.2x)",
    vault,
    usdc,
    weth,
    owner,
    borrowers,
    liquidator,
    whale,
    ltv: 0.82,
    lt: 0.86,
    lb: 0.10,
    debtCeilingUsd: Math.max(baseCeiling * 2.2, 20_000_000),
    targetPortfolioUtilization: 0.95,
    oracleShockPct: 0.22,
    quoterCurve: params.quoter_curve,
  });

  console.log("\n-------------------------------------------------------------------------");
  console.log(" COMPARISON: APP SIMULATION vs REAL UNISWAP V3 EVM EXECUTION (-22% SHOCK)");
  console.log("-------------------------------------------------------------------------");
  for (const r of [resA, resB]) {
    const qPred =
      r.predictedQuoterSlip !== null ? `${(r.predictedQuoterSlip * 100).toFixed(2)}%` : "N/A";
    console.log(`[${r.label}]`);
    console.log(
      `  Config           : LTV ${(r.ltv * 100).toFixed(0)}% · LT ${(r.lt * 100).toFixed(0)}% · LB ${(r.lb * 100).toFixed(0)}% · Ceiling $${r.debtCeilingUsd.toLocaleString()}`
    );
    console.log(`  Initial Debt     : $${r.initDebtUsd.toLocaleString(undefined, { maximumFractionDigits: 0 })}`);
    console.log(`  Pool Crash       : $${r.crashFromUsd.toFixed(2)} -> $${r.crashToUsd.toFixed(2)}`);
    console.log(`  Liquidations     : ${r.liqCount} vị thế (Dynamic CF 100%: ${r.fullCfCount}) · Seized ${r.totalWethSeizedEth.toFixed(2)} WETH (~$${r.totalNotionalUsd.toLocaleString(undefined, { maximumFractionDigits: 0 })})`);
    console.log(`  Slippage (EVM)   : ${(r.realizedSlip * 100).toFixed(2)}%  |  QuoterV2 Forecast: ${qPred}`);
    console.log(`  Bad Debt (EVM)   : $${r.badDebtUsd.toLocaleString(undefined, { maximumFractionDigits: 2 })} (${(r.badDebtPct * 100).toFixed(2)}%)`);
    console.log(`  Gas Used (EVM)   : ${r.totalGasUsed.toLocaleString()} gas`);
  }
  console.log("=========================================================================");
}

main()
  .then(() => process.exit(0))
  .catch((err) => {
    console.error(err);
    process.exit(1);
  });
