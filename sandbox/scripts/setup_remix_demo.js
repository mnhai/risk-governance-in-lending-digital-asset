const { setupRemixDemo } = require("./remix_lib");

async function main() {
  const s = await setupRemixDemo();
  console.log("=========================================================================");
  console.log(" REMIX DEMO READY · DA TAO SAN 2 VAULT + TIEN TEST");
  console.log("=========================================================================");
  console.log(`Vault A (An toan theo App) : ${s.vaultSafe}`);
  console.log(`  - Config                 : LTV ${(s.safeConfig.ltv * 100).toFixed(0)}% · LT ${(s.safeConfig.lt * 100).toFixed(0)}% · Ceiling $${s.safeConfig.ceilingUsd.toLocaleString(undefined, { maximumFractionDigits: 0 })}`);
  console.log(`  - Account #3 (Safe Borr) : ${s.safeBorrower} (Dang vay $${s.safeConfig.debtUsd.toLocaleString(undefined, { maximumFractionDigits: 0 })})`);
  console.log(`Vault B (Vuot tran App)    : ${s.vaultUnsafe}`);
  console.log(`  - Config                 : LTV ${(s.unsafeConfig.ltv * 100).toFixed(0)}% · LT ${(s.unsafeConfig.lt * 100).toFixed(0)}% · Ceiling $${s.unsafeConfig.ceilingUsd.toLocaleString(undefined, { maximumFractionDigits: 0 })}`);
  console.log(`  - Account #4 (Over Borr) : ${s.unsafeBorrower} (Dang vay $${s.unsafeConfig.debtUsd.toLocaleString(undefined, { maximumFractionDigits: 0 })})`);
  console.log("-------------------------------------------------------------------------");
  console.log(`Account #0 (Owner)         : ${s.owner}`);
  console.log(`Account #1 (Manual Test)   : ${s.manualBorrower} (${s.manualTest.wethAmountEth.toLocaleString()} WETH san sang test Vault A)`);
  console.log(`  - Input vuot tran Vault A: wethAmount=${s.manualTest.wethAmountEth}000000000000000000 · borrowUsdc6=${s.manualTest.borrowUsd}000000`);
  console.log(`Account #2 (Liquidator)    : ${s.liquidator} (Dung vi nay de bam liquidate)`);
  console.log(`Gia khoi diem (Mainnet)    : Oracle $${s.initialOracleUsd.toFixed(2)} · Uniswap V3 $${s.initialUniSpotUsd.toFixed(2)}`);
  console.log("=========================================================================");
  console.log("Buoc tiep: Chay `npm run remix-crash` de xa pool Uniswap V3 sap gia that,");
  console.log("sau do dan Vault A va Vault B vao Remix (`At Address`) de bam `liquidate`!");
}

main()
  .then(() => process.exit(0))
  .catch((err) => {
    console.error(err);
    process.exit(1);
  });
