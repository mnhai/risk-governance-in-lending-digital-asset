const path = require("path");
require("@nomicfoundation/hardhat-ethers");
require("dotenv").config({ path: path.resolve(__dirname, "../.env") });

const ALCHEMY_URL = (process.env.ALCHEMY_URL || "").trim();

/** @type import('hardhat/config').HardhatUserConfig */
module.exports = {
  solidity: {
    version: "0.8.24",
    settings: {
      optimizer: {
        enabled: true,
        runs: 200,
      },
    },
  },
  networks: {
    hardhat: {
      chainId: 1,
      forking: {
        url: ALCHEMY_URL || "https://eth.llamarpc.com",
        enabled: Boolean(ALCHEMY_URL),
      },
    },
  },
  mocha: {
    timeout: 120000,
  },
};
