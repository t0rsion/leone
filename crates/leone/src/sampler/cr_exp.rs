/* Correctly rounded exponential function for binary64 values.

Copyright (c) 2022-2026 Alexei Sibidanov <sibid@uvic.ca>.

This file is part of the CORE-MATH project
(https://core-math.gitlabpages.inria.fr/).

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

//! CORE-MATH binary64 exp, rounded to nearest with ties to even.
//! Port of commit dae5dd8c0d5bd2691b45de28c9edbe12f067c3d3.
//! Exception flags, errno, and directed rounding modes are outside this contract.

#[path = "cr_exp/batch.rs"]
pub(super) mod batch;

const FAST_ERROR: f64 = 1.64e-19;
const POLY2: f64 = f64::from_bits(0x3fc55555557e54ff);
const POLY3: f64 = f64::from_bits(0x3fa55555553a12f4);

const DB: [[f64; 3]; 21] = [
    [
        f64::from_bits(0xc038f80e06f3a04c),
        f64::from_bits(0x3fff80aafa92b498),
        f64::from_bits(0xb95191595b7e88ed),
    ],
    [
        f64::from_bits(0xc01daf3afee51991),
        f64::from_bits(0x3ff39c6240f78d70),
        f64::from_bits(0xb962b74a3833bf10),
    ],
    [
        f64::from_bits(0xbfd07e05e6e03b83),
        f64::from_bits(0x3ff8bb0d03b36f1c),
        f64::from_bits(0x3c9ffffffffffffe),
    ],
    [
        f64::from_bits(0xbfbdaf693d64fada),
        f64::from_bits(0x3ffc7f14af0a08eb),
        f64::from_bits(0xb932aa7e4ef70195),
    ],
    [
        f64::from_bits(0xbfba8f783d749a8f),
        f64::from_bits(0x3ffcd8abd4de5c33),
        f64::from_bits(0x3c9fffffffffffff),
    ],
    [
        f64::from_bits(0xbf940a990279c2c0),
        f64::from_bits(0x3fff613a44b93cdc),
        f64::from_bits(0x3c9ffffffffffffd),
    ],
    [
        f64::from_bits(0xbf2a2fefefd580df),
        f64::from_bits(0x3ffffe5d0bb7eabf),
        f64::from_bits(0x39081905a57d6a44),
    ],
    [
        f64::from_bits(0xbf1664716b68a409),
        f64::from_bits(0x3fffff4cde6a0bfb),
        f64::from_bits(0xbc9fffffffffffff),
    ],
    [
        f64::from_bits(0xbe30401ae48409b5),
        f64::from_bits(0x3feffffffdf7fca3),
        f64::from_bits(0x3c8fffffffffffff),
    ],
    [
        f64::from_bits(0xbe1ff171507f8ba5),
        f64::from_bits(0x3fefffffff007475),
        f64::from_bits(0x3c8fffffffffffff),
    ],
    [
        f64::from_bits(0xbe185e60704a3a9c),
        f64::from_bits(0x3fefffffff3d0cfd),
        f64::from_bits(0xbc8fffffffffffff),
    ],
    [
        f64::from_bits(0xbe04bd46601ae1ef),
        f64::from_bits(0x3fefffffffad0ae7),
        f64::from_bits(0xbc8fffffffffffff),
    ],
    [
        f64::from_bits(0x3ca0000000000000),
        f64::from_bits(0x3ff0000000000001),
        f64::from_bits(0xbc9fffffffffffff),
    ],
    [
        f64::from_bits(0x3dbffff7fffe0001),
        f64::from_bits(0x3ff000000001ffff),
        f64::from_bits(0x3c9fffffffffffff),
    ],
    [
        f64::from_bits(0x3dd8cd99fffb319c),
        f64::from_bits(0x3ff0000000063367),
        f64::from_bits(0xbc9fffffffffffff),
    ],
    [
        f64::from_bits(0x3e0413f33fe6ce07),
        f64::from_bits(0x3ff00000002827e7),
        f64::from_bits(0xbc9fffffffffffff),
    ],
    [
        f64::from_bits(0x3e1f8e165f8388f7),
        f64::from_bits(0x3ff00000007e3859),
        f64::from_bits(0x3c9fffffffffffff),
    ],
    [
        f64::from_bits(0x3eb282aae3169ee7),
        f64::from_bits(0x3ff00001282ab8e7),
        f64::from_bits(0xbc9fffffffffffff),
    ],
    [
        f64::from_bits(0x3ebe5ba92aa9b1ef),
        f64::from_bits(0x3ff00001e5baaf77),
        f64::from_bits(0x3c9ffffffffffffe),
    ],
    [
        f64::from_bits(0x3f76a4d1af9cc989),
        f64::from_bits(0x3ff016b4df3299d7),
        f64::from_bits(0x3c9ffffffffffffe),
    ],
    [
        f64::from_bits(0x3ffaca7ae8da5a7b),
        f64::from_bits(0x3ff557d4acd7e557),
        f64::from_bits(0xbc9fffffffffffff),
    ],
];

const T0: [[f64; 2]; 64] = [
    [
        f64::from_bits(0x0000000000000000),
        f64::from_bits(0x3ff0000000000000),
    ],
    [
        f64::from_bits(0xbc719083535b085c),
        f64::from_bits(0x3ff02c9a3e778061),
    ],
    [
        f64::from_bits(0x3c8d73e2a475b466),
        f64::from_bits(0x3ff059b0d3158574),
    ],
    [
        f64::from_bits(0x3c6186be4bb284fd),
        f64::from_bits(0x3ff0874518759bc8),
    ],
    [
        f64::from_bits(0x3c98a62e4adc610b),
        f64::from_bits(0x3ff0b5586cf9890f),
    ],
    [
        f64::from_bits(0x3c403a1727c57b55),
        f64::from_bits(0x3ff0e3ec32d3d1a2),
    ],
    [
        f64::from_bits(0xbc96c51039449b3a),
        f64::from_bits(0x3ff11301d0125b51),
    ],
    [
        f64::from_bits(0xbc932fbf9af1369e),
        f64::from_bits(0x3ff1429aaea92de0),
    ],
    [
        f64::from_bits(0xbc819041b9d78a76),
        f64::from_bits(0x3ff172b83c7d517b),
    ],
    [
        f64::from_bits(0x3c8e5b4c7b4968e4),
        f64::from_bits(0x3ff1a35beb6fcb75),
    ],
    [
        f64::from_bits(0x3c9e016e00a2643c),
        f64::from_bits(0x3ff1d4873168b9aa),
    ],
    [
        f64::from_bits(0x3c8dc775814a8496),
        f64::from_bits(0x3ff2063b88628cd6),
    ],
    [
        f64::from_bits(0x3c99b07eb6c70572),
        f64::from_bits(0x3ff2387a6e756238),
    ],
    [
        f64::from_bits(0x3c82bd339940e9da),
        f64::from_bits(0x3ff26b4565e27cdd),
    ],
    [
        f64::from_bits(0x3c8612e8afad1255),
        f64::from_bits(0x3ff29e9df51fdee1),
    ],
    [
        f64::from_bits(0x3c90024754db41d4),
        f64::from_bits(0x3ff2d285a6e4030b),
    ],
    [
        f64::from_bits(0x3c86f46ad23182e4),
        f64::from_bits(0x3ff306fe0a31b715),
    ],
    [
        f64::from_bits(0x3c932721843659a6),
        f64::from_bits(0x3ff33c08b26416ff),
    ],
    [
        f64::from_bits(0xbc963aeabf42eae0),
        f64::from_bits(0x3ff371a7373aa9cb),
    ],
    [
        f64::from_bits(0xbc75e436d661f5db),
        f64::from_bits(0x3ff3a7db34e59ff7),
    ],
    [
        f64::from_bits(0x3c8ada0911f09eba),
        f64::from_bits(0x3ff3dea64c123422),
    ],
    [
        f64::from_bits(0xbc5ef3691c309278),
        f64::from_bits(0x3ff4160a21f72e2a),
    ],
    [
        f64::from_bits(0x3c489b7a04ef80d0),
        f64::from_bits(0x3ff44e086061892d),
    ],
    [
        f64::from_bits(0x3c73c1a3b69062f0),
        f64::from_bits(0x3ff486a2b5c13cd0),
    ],
    [
        f64::from_bits(0x3c7d4397afec42e2),
        f64::from_bits(0x3ff4bfdad5362a27),
    ],
    [
        f64::from_bits(0xbc94b309d25957e3),
        f64::from_bits(0x3ff4f9b2769d2ca7),
    ],
    [
        f64::from_bits(0xbc807abe1db13cab),
        f64::from_bits(0x3ff5342b569d4f82),
    ],
    [
        f64::from_bits(0x3c99bb2c011d93ac),
        f64::from_bits(0x3ff56f4736b527da),
    ],
    [
        f64::from_bits(0x3c96324c054647ac),
        f64::from_bits(0x3ff5ab07dd485429),
    ],
    [
        f64::from_bits(0x3c9ba6f93080e65e),
        f64::from_bits(0x3ff5e76f15ad2148),
    ],
    [
        f64::from_bits(0xbc9383c17e40b497),
        f64::from_bits(0x3ff6247eb03a5585),
    ],
    [
        f64::from_bits(0xbc9bb60987591c34),
        f64::from_bits(0x3ff6623882552225),
    ],
    [
        f64::from_bits(0xbc9bdd3413b26456),
        f64::from_bits(0x3ff6a09e667f3bcd),
    ],
    [
        f64::from_bits(0xbc6bbe3a683c88aa),
        f64::from_bits(0x3ff6dfb23c651a2f),
    ],
    [
        f64::from_bits(0xbc816e4786887a9a),
        f64::from_bits(0x3ff71f75e8ec5f74),
    ],
    [
        f64::from_bits(0xbc90245957316dd4),
        f64::from_bits(0x3ff75feb564267c9),
    ],
    [
        f64::from_bits(0xbc841577ee049930),
        f64::from_bits(0x3ff7a11473eb0187),
    ],
    [
        f64::from_bits(0x3c705d02ba15797e),
        f64::from_bits(0x3ff7e2f336cf4e62),
    ],
    [
        f64::from_bits(0xbc9d4c1dd41532d8),
        f64::from_bits(0x3ff82589994cce13),
    ],
    [
        f64::from_bits(0xbc9fc6f89bd4f6ba),
        f64::from_bits(0x3ff868d99b4492ed),
    ],
    [
        f64::from_bits(0x3c96e9f156864b29),
        f64::from_bits(0x3ff8ace5422aa0db),
    ],
    [
        f64::from_bits(0x3c85cc13a2e3976f),
        f64::from_bits(0x3ff8f1ae99157736),
    ],
    [
        f64::from_bits(0xbc675fc781b57ebc),
        f64::from_bits(0x3ff93737b0cdc5e5),
    ],
    [
        f64::from_bits(0xbc9d185b7c1b85d0),
        f64::from_bits(0x3ff97d829fde4e50),
    ],
    [
        f64::from_bits(0x3c7c7c46b071f2be),
        f64::from_bits(0x3ff9c49182a3f090),
    ],
    [
        f64::from_bits(0xbc9359495d1cd532),
        f64::from_bits(0x3ffa0c667b5de565),
    ],
    [
        f64::from_bits(0xbc9d2f6edb8d41e3),
        f64::from_bits(0x3ffa5503b23e255d),
    ],
    [
        f64::from_bits(0x3c90fac90ef7fd32),
        f64::from_bits(0x3ffa9e6b5579fdbf),
    ],
    [
        f64::from_bits(0x3c97a1cd345dcc82),
        f64::from_bits(0x3ffae89f995ad3ad),
    ],
    [
        f64::from_bits(0xbc62805e3084d708),
        f64::from_bits(0x3ffb33a2b84f15fb),
    ],
    [
        f64::from_bits(0xbc75584f7e54ac3b),
        f64::from_bits(0x3ffb7f76f2fb5e47),
    ],
    [
        f64::from_bits(0x3c823dd07a2d9e84),
        f64::from_bits(0x3ffbcc1e904bc1d2),
    ],
    [
        f64::from_bits(0x3c811065895048de),
        f64::from_bits(0x3ffc199bdd85529c),
    ],
    [
        f64::from_bits(0x3c92884dff483cad),
        f64::from_bits(0x3ffc67f12e57d14b),
    ],
    [
        f64::from_bits(0x3c7503cbd1e949d9),
        f64::from_bits(0x3ffcb720dcef9069),
    ],
    [
        f64::from_bits(0xbc9cbc3743797a9c),
        f64::from_bits(0x3ffd072d4a07897c),
    ],
    [
        f64::from_bits(0x3c82ed02d75b3706),
        f64::from_bits(0x3ffd5818dcfba487),
    ],
    [
        f64::from_bits(0x3c9c2300696db533),
        f64::from_bits(0x3ffda9e603db3285),
    ],
    [
        f64::from_bits(0xbc91a5cd4f184b5c),
        f64::from_bits(0x3ffdfc97337b9b5f),
    ],
    [
        f64::from_bits(0x3c839e8980a9cc90),
        f64::from_bits(0x3ffe502ee78b3ff6),
    ],
    [
        f64::from_bits(0xbc9e9c23179c2894),
        f64::from_bits(0x3ffea4afa2a490da),
    ],
    [
        f64::from_bits(0x3c9dc7f486a4b6b1),
        f64::from_bits(0x3ffefa1bee615a27),
    ],
    [
        f64::from_bits(0x3c99d3e12dd8a18d),
        f64::from_bits(0x3fff50765b6e4540),
    ],
    [
        f64::from_bits(0x3c874853f3a5931f),
        f64::from_bits(0x3fffa7c1819e90d8),
    ],
];

const T1: [[f64; 2]; 64] = [
    [
        f64::from_bits(0x0000000000000000),
        f64::from_bits(0x3ff0000000000000),
    ],
    [
        f64::from_bits(0x3c9ae8e38c59c72c),
        f64::from_bits(0x3ff000b175effdc7),
    ],
    [
        f64::from_bits(0xbc57b5d0d58ea8f4),
        f64::from_bits(0x3ff00162f3904052),
    ],
    [
        f64::from_bits(0x3c94115cb6b16a8d),
        f64::from_bits(0x3ff0021478e11ce6),
    ],
    [
        f64::from_bits(0xbc8d7c96f201bb2e),
        f64::from_bits(0x3ff002c605e2e8cf),
    ],
    [
        f64::from_bits(0x3c984711d4c35ea0),
        f64::from_bits(0x3ff003779a95f959),
    ],
    [
        f64::from_bits(0xbc80484245243778),
        f64::from_bits(0x3ff0042936faa3d8),
    ],
    [
        f64::from_bits(0xbc94b237da2025fa),
        f64::from_bits(0x3ff004dadb113da0),
    ],
    [
        f64::from_bits(0xbc75e00e62d6b30e),
        f64::from_bits(0x3ff0058c86da1c0a),
    ],
    [
        f64::from_bits(0x3c9a1d6cedbb9480),
        f64::from_bits(0x3ff0063e3a559473),
    ],
    [
        f64::from_bits(0xbc94acf197a00141),
        f64::from_bits(0x3ff006eff583fc3d),
    ],
    [
        f64::from_bits(0xbc6eaf2ea42391a6),
        f64::from_bits(0x3ff007a1b865a8ca),
    ],
    [
        f64::from_bits(0x3c7da93f90835f7a),
        f64::from_bits(0x3ff0085382faef83),
    ],
    [
        f64::from_bits(0xbc86a79084ab0937),
        f64::from_bits(0x3ff00905554425d4),
    ],
    [
        f64::from_bits(0x3c986364f8fbe8f8),
        f64::from_bits(0x3ff009b72f41a12b),
    ],
    [
        f64::from_bits(0xbc882e8e14e3110b),
        f64::from_bits(0x3ff00a6910f3b6fd),
    ],
    [
        f64::from_bits(0xbc84f6b2a7609f72),
        f64::from_bits(0x3ff00b1afa5abcbf),
    ],
    [
        f64::from_bits(0xbc7e1a258ea8f71a),
        f64::from_bits(0x3ff00bcceb7707ec),
    ],
    [
        f64::from_bits(0x3c74362ca5bc26f2),
        f64::from_bits(0x3ff00c7ee448ee02),
    ],
    [
        f64::from_bits(0x3c9095a56c919d02),
        f64::from_bits(0x3ff00d30e4d0c483),
    ],
    [
        f64::from_bits(0xbc6406ac4e81a646),
        f64::from_bits(0x3ff00de2ed0ee0f5),
    ],
    [
        f64::from_bits(0x3c9b5a6902767e08),
        f64::from_bits(0x3ff00e94fd0398e0),
    ],
    [
        f64::from_bits(0xbc991b2060859320),
        f64::from_bits(0x3ff00f4714af41d3),
    ],
    [
        f64::from_bits(0x3c8427068ab22306),
        f64::from_bits(0x3ff00ff93412315c),
    ],
    [
        f64::from_bits(0x3c9c1d0660524e08),
        f64::from_bits(0x3ff010ab5b2cbd11),
    ],
    [
        f64::from_bits(0xbc9e7bdfb3204be8),
        f64::from_bits(0x3ff0115d89ff3a8b),
    ],
    [
        f64::from_bits(0x3c8843aa8b9cbbc6),
        f64::from_bits(0x3ff0120fc089ff63),
    ],
    [
        f64::from_bits(0xbc734104ee7edae8),
        f64::from_bits(0x3ff012c1fecd613b),
    ],
    [
        f64::from_bits(0xbc72b6aeb6176892),
        f64::from_bits(0x3ff0137444c9b5b5),
    ],
    [
        f64::from_bits(0x3c7a8cd33b8a1bb3),
        f64::from_bits(0x3ff01426927f5278),
    ],
    [
        f64::from_bits(0x3c72edc08e5da99a),
        f64::from_bits(0x3ff014d8e7ee8d2f),
    ],
    [
        f64::from_bits(0x3c857ba2dc7e0c72),
        f64::from_bits(0x3ff0158b4517bb88),
    ],
    [
        f64::from_bits(0x3c9b61299ab8cdb8),
        f64::from_bits(0x3ff0163da9fb3335),
    ],
    [
        f64::from_bits(0xbc990565902c5f43),
        f64::from_bits(0x3ff016f0169949ed),
    ],
    [
        f64::from_bits(0x3c870fc41c5c2d54),
        f64::from_bits(0x3ff017a28af25567),
    ],
    [
        f64::from_bits(0x3c94b9a6e145d76c),
        f64::from_bits(0x3ff018550706ab62),
    ],
    [
        f64::from_bits(0xbc7008eff5142bfa),
        f64::from_bits(0x3ff019078ad6a19f),
    ],
    [
        f64::from_bits(0xbc977669f033c7de),
        f64::from_bits(0x3ff019ba16628de2),
    ],
    [
        f64::from_bits(0xbc909bb78eeead0a),
        f64::from_bits(0x3ff01a6ca9aac5f3),
    ],
    [
        f64::from_bits(0x3c9371231477ece4),
        f64::from_bits(0x3ff01b1f44af9f9e),
    ],
    [
        f64::from_bits(0x3c75e7626621eb5a),
        f64::from_bits(0x3ff01bd1e77170b4),
    ],
    [
        f64::from_bits(0xbc9bc72b100828a4),
        f64::from_bits(0x3ff01c8491f08f08),
    ],
    [
        f64::from_bits(0xbc6ce39cbbab8bbe),
        f64::from_bits(0x3ff01d37442d5070),
    ],
    [
        f64::from_bits(0x3c816996709da2e5),
        f64::from_bits(0x3ff01de9fe280ac8),
    ],
    [
        f64::from_bits(0xbc8c11f5239bf536),
        f64::from_bits(0x3ff01e9cbfe113ef),
    ],
    [
        f64::from_bits(0x3c8e1d4eb5edc6b4),
        f64::from_bits(0x3ff01f4f8958c1c6),
    ],
    [
        f64::from_bits(0xbc9afb99946ee3f0),
        f64::from_bits(0x3ff020025a8f6a35),
    ],
    [
        f64::from_bits(0xbc98f06d8a148a32),
        f64::from_bits(0x3ff020b533856324),
    ],
    [
        f64::from_bits(0xbc82bf310fc54eb8),
        f64::from_bits(0x3ff02168143b0281),
    ],
    [
        f64::from_bits(0xbc9c95a035eb4177),
        f64::from_bits(0x3ff0221afcb09e3e),
    ],
    [
        f64::from_bits(0xbc9491793e46834c),
        f64::from_bits(0x3ff022cdece68c4f),
    ],
    [
        f64::from_bits(0xbc73e8d0d9c4908f),
        f64::from_bits(0x3ff02380e4dd22ad),
    ],
    [
        f64::from_bits(0xbc9314aa16278aa4),
        f64::from_bits(0x3ff02433e494b755),
    ],
    [
        f64::from_bits(0x3c848daf888e9650),
        f64::from_bits(0x3ff024e6ec0da046),
    ],
    [
        f64::from_bits(0x3c856dc8046821f4),
        f64::from_bits(0x3ff02599fb483385),
    ],
    [
        f64::from_bits(0x3c945b42356b9d46),
        f64::from_bits(0x3ff0264d1244c719),
    ],
    [
        f64::from_bits(0xbc7082ef51b61d7e),
        f64::from_bits(0x3ff027003103b10e),
    ],
    [
        f64::from_bits(0x3c72106ed0920a32),
        f64::from_bits(0x3ff027b357854772),
    ],
    [
        f64::from_bits(0xbc9fd4cf26ea5d11),
        f64::from_bits(0x3ff0286685c9e059),
    ],
    [
        f64::from_bits(0xbc909f8775e78085),
        f64::from_bits(0x3ff02919bbd1d1d8),
    ],
    [
        f64::from_bits(0x3c564cbba902ca25),
        f64::from_bits(0x3ff029ccf99d720a),
    ],
    [
        f64::from_bits(0x3c94383ef231d208),
        f64::from_bits(0x3ff02a803f2d170d),
    ],
    [
        f64::from_bits(0x3c94a47a505b3a46),
        f64::from_bits(0x3ff02b338c811703),
    ],
    [
        f64::from_bits(0x3c9e47120223467f),
        f64::from_bits(0x3ff02be6e199c811),
    ],
];

const FRACTION: u64 = (1 << 52) - 1;
const SCALE: f64 = f64::from_bits(0x40b71547652b82fe);
const L2H: f64 = f64::from_bits(0x3f262e42ff000000);
const L2L: f64 = f64::from_bits(0x3d0718432a1b0e26);
const L2LL: f64 = f64::from_bits(0x3999ff0342542fc3);
const CH: [[f64; 2]; 7] = [
    [f64::from_bits(0x3ff0000000000000), 0.0],
    [
        f64::from_bits(0x3fe0000000000000),
        f64::from_bits(0x39c712f72ecec2cf),
    ],
    [
        f64::from_bits(0x3fc5555555555555),
        f64::from_bits(0x3c65555555554d07),
    ],
    [
        f64::from_bits(0x3fa5555555555555),
        f64::from_bits(0x3c455194d28275da),
    ],
    [
        f64::from_bits(0x3f81111111111111),
        f64::from_bits(0x3c012faa0e1c0f7b),
    ],
    [
        f64::from_bits(0x3f56c16c16da6973),
        f64::from_bits(0xbbf4ba45ab25d2a3),
    ],
    [
        f64::from_bits(0x3f2a01a019eb7f31),
        f64::from_bits(0xbbc9091d845ecd36),
    ],
];

/// Returns an exact sum expansion in nearest mode when |x| >= |y|.
#[inline]
pub(super) fn fast_two_sum(x: f64, y: f64) -> (f64, f64) {
    let sum = x + y;
    let z = sum - x;
    (sum, y - z)
}

#[inline]
fn fast_sum(xh: f64, xl: f64, yh: f64, yl: f64) -> (f64, f64) {
    let (sh, sl) = fast_two_sum(xh, yh);
    (sh, (xl + yl) + sl)
}

#[inline]
fn mul_dd(xh: f64, xl: f64, ch: f64, cl: f64) -> (f64, f64) {
    let high = ch * xh;
    (high, (ch * xl + cl * xh) + ch.mul_add(xh, -high))
}

/// Algorithm 4 of Jeannerod et al., HAL hal-05517451, with upstream's unfused low products.
#[inline]
fn fast_fma_dw(ah: f64, al: f64, bh: f64, bl: f64, ch: f64, cl: f64) -> (f64, f64) {
    let dh = ah.mul_add(bh, ch);
    let t = ch - dh;
    let e = ah.mul_add(bh, t);
    let f = e + cl;
    let g = ah * bl + f;
    (dh, al * bh + g)
}

fn polynomial_dd(xh: f64, xl: f64) -> (f64, f64) {
    let [mut ch, mut cl] = CH[6];
    for c in CH[..6].iter().rev() {
        (ch, cl) = fast_fma_dw(xh, xl, ch, cl, c[0], c[1]);
    }
    (ch, cl)
}

#[inline]
fn scale_exponent(x: f64, exponent: i64) -> f64 {
    f64::from_bits(x.to_bits().wrapping_add((exponent as u64) << 52))
}

#[inline(never)]
fn exp_database(x: f64, fallback: f64) -> f64 {
    let mut a = 0;
    let mut b = DB.len();
    while a + 1 < b {
        let middle = (a + b) / 2;
        if x < DB[middle][0] {
            b = middle;
        } else {
            a = middle;
        }
    }
    if x == DB[a][0] {
        DB[a][1] + DB[a][2]
    } else {
        fallback
    }
}

// Table products stay in [1, 4), so Dekker splitting cannot overflow or underflow.
const fn table_product(i0: usize, i1: usize) -> [f64; 2] {
    let [xl, x] = T0[i0];
    let [yl, y] = T1[i1];
    let split_x = x * 134_217_729.0;
    let xh = split_x - (split_x - x);
    let low_x = x - xh;
    let split_y = y * 134_217_729.0;
    let yh = split_y - (split_y - y);
    let low_y = y - yh;
    let high = x * y;
    let error = low_x * low_y - (((high - xh * yh) - low_x * yh) - xh * low_y);
    [high, (y * xl + yl * x) + error]
}

const fn reduction_table() -> [[f64; 2]; 4096] {
    let mut table = [[0.0; 2]; 4096];
    let mut index = 0;
    while index < table.len() {
        table[index] = table_product(index >> 6, index & 0x3f);
        index += 1;
    }
    table
}

static REDUCTION_TABLE: [[f64; 2]; 4096] = reduction_table();

#[inline]
fn reduction(x: f64) -> (f64, i64, f64, f64) {
    // |x * SCALE| < 2^23. The offset has unit spacing on both sides.
    // Its low bits encode the rounded integer without a float-to-integer conversion.
    const OFFSET: f64 = 6_755_399_441_055_744.0;
    let rounded = x * SCALE + OFFSET;
    let t = rounded - OFFSET;
    let jt = rounded.to_bits().wrapping_sub(OFFSET.to_bits()) as i64;
    let [th, tl] = REDUCTION_TABLE[(jt & 0xfff) as usize];
    (t, jt >> 12, th, tl)
}

#[cold]
#[inline(never)]
fn exp_accurate(x: f64) -> f64 {
    let (t, ie, th, tl) = reduction(x);
    // |t| < 2^23 and L2H has 29 significant bits, so L2H*t is exact.
    let dx = x - L2H * t;
    let dxl = L2L * t;
    let dxll = L2LL * t + L2L.mul_add(t, -dxl);
    let (dxh, dxl) = fast_two_sum(dx, dxl);
    let dxl = dxl + dxll;
    let (fh, fl) = polynomial_dd(dxh, dxl);
    let (fh, fl) = mul_dd(dxh, dxl, fh, fl);
    let (fh, fl) = mul_dd(fh, fl, th, tl);
    let (fh, fl) = fast_sum(th, tl, fh, fl);
    accurate_scale(x, ie, fh, fl)
}

fn accurate_scale(x: f64, ie: i64, fh: f64, fl: f64) -> f64 {
    if x.to_bits() > 0xc086232bdd7abcd2 {
        let offset = f64::from_bits(((1 - ie) as u64) << 52);
        let (fh, error) = fast_two_sum(offset, fh);
        let fl = fl + error;
        f64::from_bits((fh + fl).to_bits() & FRACTION)
    } else {
        let (mut fh, fl) = fast_two_sum(fh, fl);
        let d = fl.to_bits().wrapping_add(4) & FRACTION;
        if d <= 4 {
            fh = exp_database(x, fh);
        }
        scale_exponent(fh, ie)
    }
}

fn extreme(x: f64, magnitude: u64) -> Option<f64> {
    if magnitude > 0x7ff0000000000000 {
        return Some(x + x);
    }
    if magnitude == 0x7ff0000000000000 {
        return Some(if x.is_sign_negative() { 0.0 } else { x });
    }
    if x.is_sign_positive() {
        return Some(f64::INFINITY);
    }
    if magnitude >= 0x40874910d52d3052 {
        return Some(0.0);
    }
    None
}

/// Returns the correctly rounded binary64 exponential in round-to-nearest, ties-to-even mode.
#[inline]
pub(crate) fn cr_exp(x: f64) -> f64 {
    let magnitude = x.to_bits() & (u64::MAX >> 1);
    if magnitude <= 0x3c90000000000000 {
        return 1.0 + x;
    }
    if magnitude >= 0x40862e42fefa39f0 {
        if let Some(result) = extreme(x, magnitude) {
            return result;
        }
    }
    let (t, ie, th, tl) = reduction(x);
    // Cody-Waite reduction is exact in its high product, as in exp_accurate.
    let dx = (x - L2H * t) + L2L * t;
    let dx2 = dx * dx;
    // The degree-four approximation has absolute error bounded by 2^-76.173.
    let p = (1.0 + dx * 0.5) + dx2 * (POLY2 + dx * POLY3);
    let tx = th * dx;
    let fl = tl + tx * p;
    fast_scale(x, ie, th, fl)
}

#[inline]
fn fast_scale(x: f64, ie: i64, mut fh: f64, mut fl: f64) -> f64 {
    let subnormal = x.to_bits() > 0xc086232bdd7abcd2;
    if subnormal {
        let offset = f64::from_bits(((1 - ie) as u64) << 52);
        let (high, error) = fast_two_sum(offset, fh);
        fh = high;
        fl += error;
    }
    let upper = fh + (fl + FAST_ERROR);
    let lower = fh + (fl - FAST_ERROR);
    if upper != lower {
        return exp_accurate(x);
    }
    if subnormal {
        f64::from_bits(lower.to_bits() & FRACTION)
    } else {
        scale_exponent(lower, ie)
    }
}

#[cfg(test)]
mod table_tests {
    use super::*;

    #[test]
    fn table_products_match_fused_products() {
        for (index, entry) in REDUCTION_TABLE.iter().enumerate() {
            let [xl, xh] = T0[index >> 6];
            let [yl, yh] = T1[index & 0x3f];
            let (high, low) = mul_dd(xh, xl, yh, yl);
            assert_eq!(entry.map(f64::to_bits), [high.to_bits(), low.to_bits()]);
        }
    }

    #[test]
    fn integer_reduction_matches_ties_even() {
        for integer in -4_500_000..4_500_000 {
            let x = (f64::from(integer) + 0.5) / SCALE;
            for value in [x.next_down(), x, x.next_up()] {
                let (t, ie, th, tl) = reduction(value);
                let expected = (value * SCALE).round_ties_even();
                let integer = expected as i64;
                assert_eq!(t, expected);
                assert_eq!(ie, integer >> 12);
                assert_eq!([th, tl], REDUCTION_TABLE[(integer & 0xfff) as usize]);
            }
        }
    }
}
