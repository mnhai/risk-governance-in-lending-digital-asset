const fs = require("fs");
const path = require("path");
const { ethers, network } = require("hardhat");

const WETH_ADDR = "0xC02aaA39b223FE8D0A0e5C4F27eAD9083C756Cc2";
const USDC_ADDR = "0xA0b86991c6218b36c1d19D4a2e9Eb0cE3606eB48";
const SWAP_ROUTER_ADDR = "0xE592427A0AEce92De3Edee1F18E0157C05861564";

const PARAMS_FILE = path.resolve(__dirname, "../last_params.json");
const STATE_FILE = path.resolve(__dirname, "../remix_state.json");

const ERC20_ABI = [
  "function balanceOf(address) view returns (uint256)",
  "function approve(address,uint256) returns (bool)",
];
const WETH_ABI = [...ERC20_ABI, "function deposit() payable"];
const ROUTER_ABI = [
  "function exactInputSingle((address tokenIn, address tokenOut, uint24 fee, address recipient, uint256 deadline, uint256 amountIn, uint256 amountOutMinimum, uint160 sqrtPriceLimitX96)) payable returns (uint256 amountOut)",
];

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
  throw new Error("Could not locate USDC balance storage slot");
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

async function setupRemixDemo() {
  const params = fs.existsSync(PARAMS_FILE)
    ? JSON.parse(fs.readFileSync(PARAMS_FILE, "utf8"))
    : {};
  const rec = params.haircut_50 || params.baseline || {
    ltv: 0.72,
    lt: 0.85,
    lb: 0.06,
    debt_ceiling_usd: 5_400_000,
  };

  const signers = await ethers.getSigners();
  const [owner, manualBorrower, liquidator, safeBorrower, unsafeBorrower] = signers;

  const VaultFactory = await ethers.getContractFactory("FlexLendingVault");
  const aprBps = Math.round((params.borrow_apr || 0.05) * 10000);
  const hfThresh = ethers.parseEther(String(params.hf_full_liquidation_threshold || 0.95));

  const safeCeilingUsd = Number(rec.debt_ceiling_usd || 5_400_000);
  const safeLtv = Number(rec.ltv || 0.72);
  const safeLt = Number(rec.lt || 0.85);
  const safeLb = Number(rec.lb || 0.06);

  const vaultSafe = await VaultFactory.connect(owner).deploy(
    Math.round(safeLtv * 10000),
    Math.round(safeLt * 10000),
    Math.round(safeLb * 10000),
    BigInt(Math.round(safeCeilingUsd * 1e6)),
    aprBps,
    true,
    hfThresh
  );
  await vaultSafe.waitForDeployment();
  const vaultSafeAddr = await vaultSafe.getAddress();

  const unsafeCeilingUsd = Math.max(safeCeilingUsd * 3.5, 20_000_000);
  const unsafeLtv = 0.82;
  const unsafeLt = 0.86;
  const unsafeLb = 0.10;
  const vaultUnsafe = await VaultFactory.connect(owner).deploy(
    Math.round(unsafeLtv * 10000),
    Math.round(unsafeLt * 10000),
    Math.round(unsafeLb * 10000),
    BigInt(Math.round(unsafeCeilingUsd * 1e6)),
    aprBps,
    true,
    hfThresh
  );
  await vaultUnsafe.waitForDeployment();
  const vaultUnsafeAddr = await vaultUnsafe.getAddress();

  const usdc = new ethers.Contract(USDC_ADDR, ERC20_ABI, owner);
  const vaultFundingUsdc = BigInt(Math.max(50_000_000, Math.ceil(unsafeCeilingUsd * 1.5))) * 1_000_000n;
  await setUsdcBalance(usdc, vaultSafeAddr, vaultFundingUsdc);
  await setUsdcBalance(usdc, vaultUnsafeAddr, vaultFundingUsdc);

  const weth = new ethers.Contract(WETH_ADDR, WETH_ABI, owner);
  const oracleUsd = Number(await vaultSafe.getOraclePriceUsd8()) / 1e8;
  const uniSpotUsd = Number(await vaultSafe.getUniswapSpotPriceUsd8()) / 1e8;

  // Account #1: ready for manual depositAndBorrow / DebtCeilingExceeded testing on Vault A
  const manualBorrowUsd = Math.ceil((safeCeilingUsd + 2_000_000) / 1_000_000) * 1_000_000;
  const manualEthNeeded = Math.max(5000, Math.ceil((manualBorrowUsd * 1.15) / (safeLtv * oracleUsd)));
  const manualWeth = await fundWeth(manualBorrower, manualEthNeeded);
  await (await weth.connect(manualBorrower).approve(vaultSafeAddr, manualWeth)).wait();

  // Account #3: Safe borrower position on Vault A (~40% of Safe Debt Ceiling, capped at $2.2M so single-tx swap stays 0% bad debt)
  const safeDebtUsd = Math.min(safeCeilingUsd * 0.40, 2_200_000);
  const safeCollEth = (safeDebtUsd / (safeLtv * oracleUsd)) * 1.003;
  const safeWethWei = await fundWeth(safeBorrower, safeCollEth);
  await (await weth.connect(safeBorrower).approve(vaultSafeAddr, safeWethWei)).wait();
  await (
    await vaultSafe
      .connect(safeBorrower)
      .depositAndBorrow(safeWethWei, BigInt(Math.floor(safeDebtUsd * 1e6)))
  ).wait();

  // Account #4: Unsafe over-ceiling borrower position on Vault B ($18M borrowed at 82% LTV)
  const unsafeDebtUsd = Math.min(unsafeCeilingUsd * 0.90, 18_000_000);
  const unsafeCollEth = (unsafeDebtUsd / (unsafeLtv * oracleUsd)) * 1.003;
  const unsafeWethWei = await fundWeth(unsafeBorrower, unsafeCollEth);
  await (await weth.connect(unsafeBorrower).approve(vaultUnsafeAddr, unsafeWethWei)).wait();
  await (
    await vaultUnsafe
      .connect(unsafeBorrower)
      .depositAndBorrow(unsafeWethWei, BigInt(Math.floor(unsafeDebtUsd * 1e6)))
  ).wait();

  const state = {
    vaultSafe: vaultSafeAddr,
    vaultUnsafe: vaultUnsafeAddr,
    owner: owner.address,
    manualBorrower: manualBorrower.address,
    liquidator: liquidator.address,
    safeBorrower: safeBorrower.address,
    unsafeBorrower: unsafeBorrower.address,
    initialOracleUsd: oracleUsd,
    initialUniSpotUsd: uniSpotUsd,
    manualTest: { wethAmountEth: manualEthNeeded, borrowUsd: manualBorrowUsd },
    safeConfig: { ltv: safeLtv, lt: safeLt, lb: safeLb, ceilingUsd: safeCeilingUsd, debtUsd: safeDebtUsd },
    unsafeConfig: { ltv: unsafeLtv, lt: unsafeLt, lb: unsafeLb, ceilingUsd: unsafeCeilingUsd, debtUsd: unsafeDebtUsd },
  };
  fs.writeFileSync(STATE_FILE, JSON.stringify(state, null, 2), "utf8");
  return state;
}

async function crashRemixPool(targetDropFrac = 0.23) {
  if (!fs.existsSync(STATE_FILE)) {
    throw new Error("Chua tim thay sandbox/remix_state.json. Hay chay `npm run remix-setup` truoc!");
  }
  const state = JSON.parse(fs.readFileSync(STATE_FILE, "utf8"));
  const signers = await ethers.getSigners();
  const [owner, , , , , whale] = signers;

  const vaultSafe = await ethers.getContractAt("FlexLendingVault", state.vaultSafe, owner);
  const vaultUnsafe = await ethers.getContractAt("FlexLendingVault", state.vaultUnsafe, owner);
  const router = new ethers.Contract(SWAP_ROUTER_ADDR, ROUTER_ABI, whale);
  const weth = new ethers.Contract(WETH_ADDR, WETH_ABI, whale);

  const initialSpot8 = await vaultSafe.getUniswapSpotPriceUsd8();
  const targetSpot8 = (initialSpot8 * BigInt(Math.round((1 - targetDropFrac) * 10000))) / 10000n;

  await fundWeth(whale, 50000);
  await (await weth.approve(SWAP_ROUTER_ADDR, ethers.MaxUint256)).wait();

  let totalSoldEth = 0;
  for (let step = 0; step < 15; step++) {
    const curSpot8 = await vaultSafe.getUniswapSpotPriceUsd8();
    if (curSpot8 <= targetSpot8) break;
    const remFrac = Number(curSpot8 - targetSpot8) / Number(curSpot8);
    const chunkEth = Math.min(3500, Math.max(250, Math.round(remFrac * 26000)));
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
    totalSoldEth += chunkEth;
  }

  // Advance 7 days to accrue Borrow APR and sync Oracle price to crashed Uniswap spot
  await network.provider.send("evm_increaseTime", [7 * 86400]);
  await network.provider.send("evm_mine");

  const crashedSpot8 = await vaultSafe.getUniswapSpotPriceUsd8();
  await (await vaultSafe.setStressOraclePrice(crashedSpot8)).wait();
  await (await vaultUnsafe.setStressOraclePrice(crashedSpot8)).wait();

  const safeHf18 = await vaultSafe.healthFactor(state.safeBorrower);
  const unsafeHf18 = await vaultUnsafe.healthFactor(state.unsafeBorrower);

  return {
    state,
    initialSpotUsd: Number(initialSpot8) / 1e8,
    crashedSpotUsd: Number(crashedSpot8) / 1e8,
    totalSoldEth,
    safeHf: Number(ethers.formatEther(safeHf18)),
    unsafeHf: Number(ethers.formatEther(unsafeHf18)),
  };
}

module.exports = {
  STATE_FILE,
  setupRemixDemo,
  crashRemixPool,
};
