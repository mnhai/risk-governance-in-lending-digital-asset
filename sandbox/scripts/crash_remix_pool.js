const { crashRemixPool } = require("./remix_lib");

async function main() {
  const res = await crashRemixPool(0.23);
  const dropPct = ((res.crashedSpotUsd - res.initialSpotUsd) / res.initialSpotUsd) * 100;
  console.log("=========================================================================");
  console.log(" POOL UNISWAP V3 DA SAP GIA THAT TREN MAINNET FORK!");
  console.log("=========================================================================");
  console.log(`Uniswap V3 Spot : $${res.initialSpotUsd.toFixed(2)} -> $${res.crashedSpotUsd.toFixed(2)} (${dropPct.toFixed(2)}%)`);
  console.log(`Khoi luong xa   : ${res.totalSoldEth.toLocaleString()} WETH da ban vao pool 0x8ad5...`);
  console.log(`Vault A Safe HF : ${res.safeHf.toFixed(3)} (< 0.95 => Dynamic CF 100%)`);
  console.log(`Vault B Over HF : ${res.unsafeHf.toFixed(3)} (< 0.95 => Dynamic CF 100%)`);
  console.log("-------------------------------------------------------------------------");
  console.log("HUONG DAN BAM TREN REMIX IDE (Chon Account #2 - Liquidator):");
  console.log(`  1) Dan Vault A (${res.state.vaultSafe}) vao At Address`);
  console.log(`     -> Bam liquidate(${res.state.safeBorrower})`);
  console.log(`     -> Ky vong: Bad Debt = 0, totalDebtUsd6 = 0`);
  console.log(`  2) Dan Vault B (${res.state.vaultUnsafe}) vao At Address`);
  console.log(`     -> Bam liquidate(${res.state.unsafeBorrower})`);
  console.log(`     -> Ky vong: Truot gia > 30%, totalBadDebtUsd6 phat sinh hang trieu USD!`);
  console.log("=========================================================================");
}

main()
  .then(() => process.exit(0))
  .catch((err) => {
    console.error(err);
    process.exit(1);
  });
