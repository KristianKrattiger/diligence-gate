# Stage 5 Reserve G2b Manual Audit Packet (30 Denied Claims, seed=42)

## glm_base_01 | arm=glm_base | task=117 | c2 (extracted)
- **Denial codes:** `['ANCHOR_NOT_FOUND']`
- **Missing terms:** `[]`
- **Claim text:** Yum! states its property and casualty reserves have 'substantially mitigated the potential negative impact of adverse developments and/or volatility,' while also warning that changes in actuarial loss estimates could be material.
- **Anchor 1** (`NOT_FOUND`, `sec_YUM_10-K_2024-02-20_0::c0195`): `Due to the inherent volatility of actuarially determined property and casualty loss estimates, it is reasonably possible that we could experience changes in estimated losses which could be material. We believe that we ha`
  - Chunk snippet: `, although such risk may not be reduced in the context of a bankruptcy or other similar restructuring of a large franchisee or group of franchisees. Accordingly, the liability recorded for our expected exposure under such leases at both December 31, 2023 and 2022 was not material. Insurance Programs We are self-insured for a substantial portion of our current and prior years’ coverage including property and casualty losses. To mitigate the cost of our exposures for certain property and casualty `

## glm_base_02 | arm=glm_base | task=28 | c14 (extracted)
- **Denial codes:** `['UNGROUNDED_TERM']`
- **Missing terms:** `['TLANDO']`
- **Claim text:** Total stockholders' equity was $96,991 thousand at September 30, 2022, and a contingent liability of $129,772 thousand was recorded related to TLANDO.
- **Anchor 1** (`EXACT`, `sec_HALO_10-Q_2022-11-08_0::c0007`): `Contingent liability | 129,772 | —`
  - Chunk snippet: `tacks, security breaches or system breakdowns may disrupt our operations and harm our operating results and reputation. 5 PART I — FINANCIAL INFORMATION Item 1. Financial Statements HALOZYME THERAPEUTICS, INC. CONDENSED CONSOLIDATED BALANCE SHEETS (Unaudited) (In thousands, except per share amounts)  September 30, 2022 | December 31, 2021  ASSETS  Current assets:  Cash and cash equivalents | $ | 147,159 | $ | 118,719  Marketable securities, available-for-sale | 118,425 | 622,203  Accounts receiv`

## glm_base_03 | arm=glm_base | task=10 | c3 (derived)
- **Denial codes:** `['ARITHMETIC_MISMATCH', 'UNGROUNDED_TERM']`
- **Missing terms:** `['118', '413', '373']`
- **Derivation:** `ok=False` | `ungrounded_operands: lit2=373.0`
- **Claim text:** Including lending commitments, total IS CRE ACL fell $118M, from $413M (loans $373M + LC $40M) to $295M (loans $283M + LC $12M), with a $28M provision release on CRE lending commitments.
- **Anchor 1** (`EXACT`, `sec_MS_10-K_2026-02-19_0::c0184`): `Beginning balance | $ | 507 | $ | 88 | $ | 40 | $ | 5 | $ | 640`
  - Chunk snippet: `ge-offs | (24) | — | (173) | — | (197)  Recoveries | — | — | 22 | — | 22  Net (charge-offs)/recoveries | (24) | — | (151) | — | (175)  Provision (release) | 75 | 59 | 47 | 4 | 185  Other | 9 | 2 | 14 | (1) | 24  Ending balance | $ | 260 | $ | 201 | $ | 283 | $ | 20 | $ | 764  ACL—Lending commitments  Beginning balance | $ | 507 | $ | 88 | $ | 40 | $ | 5 | $ | 640  Provision (release) | 101 | 46 | (28) | (2) | 117  Other | 17 | 3 | — | 3 | 23  Ending balance | $ | 625 | $ | 137 | $ | 12 | $ | 6 |`
- **Anchor 2** (`EXACT`, `sec_MS_10-K_2026-02-19_0::c0184`): `Provision (release) | 101 | 46 | (28) | (2) | 117`
  - Chunk snippet: `ge-offs | (24) | — | (173) | — | (197)  Recoveries | — | — | 22 | — | 22  Net (charge-offs)/recoveries | (24) | — | (151) | — | (175)  Provision (release) | 75 | 59 | 47 | 4 | 185  Other | 9 | 2 | 14 | (1) | 24  Ending balance | $ | 260 | $ | 201 | $ | 283 | $ | 20 | $ | 764  ACL—Lending commitments  Beginning balance | $ | 507 | $ | 88 | $ | 40 | $ | 5 | $ | 640  Provision (release) | 101 | 46 | (28) | (2) | 117  Other | 17 | 3 | — | 3 | 23  Ending balance | $ | 625 | $ | 137 | $ | 12 | $ | 6 |`
- **Anchor 3** (`EXACT`, `sec_MS_10-K_2026-02-19_0::c0184`): `Ending balance | $ | 625 | $ | 137 | $ | 12 | $ | 6 | $ | 780`
  - Chunk snippet: `ge-offs | (24) | — | (173) | — | (197)  Recoveries | — | — | 22 | — | 22  Net (charge-offs)/recoveries | (24) | — | (151) | — | (175)  Provision (release) | 75 | 59 | 47 | 4 | 185  Other | 9 | 2 | 14 | (1) | 24  Ending balance | $ | 260 | $ | 201 | $ | 283 | $ | 20 | $ | 764  ACL—Lending commitments  Beginning balance | $ | 507 | $ | 88 | $ | 40 | $ | 5 | $ | 640  Provision (release) | 101 | 46 | (28) | (2) | 117  Other | 17 | 3 | — | 3 | 23  Ending balance | $ | 625 | $ | 137 | $ | 12 | $ | 6 |`

## glm_base_04 | arm=glm_base | task=146 | c7 (extracted)
- **Denial codes:** `['UNGROUNDED_TERM']`
- **Missing terms:** `['OPEB']`
- **Claim text:** Electric O&M rose $44M primarily from storm costs ($26M) and pension/OPEB costs ($11M); taxes rose $37M primarily from property taxes ($26M).
- **Anchor 1** (`EXACT`, `sec_ED_10-Q_2021-05-06_0::c0092`): `primarily due to higher storm-related costs ($26 million) and higher costs for pension and other postretirement benefits ($11 million)`
  - Chunk snippet: `mpacts,” above. Operating revenues increased $198 million in t he three months ended March 31, 2021 compared with the 2020 period primarily due to higher purchased power expenses ($119 million), higher fuel expenses ($15 million) and an increase in revenues from the electric rate plan ($54 million).  55 Purchased power expenses increased $119 million in the three months ended March 31, 2021 compared with the 2020 period due to higher purchased volumes ($70 million) and unit costs ($49 million). `
- **Anchor 2** (`EXACT`, `sec_ED_10-Q_2021-05-06_0::c0092`): `higher property taxes ($26 million), higher state and local taxes ($7 million) and lower deferral of under-collected property taxes ($4 million)`
  - Chunk snippet: `mpacts,” above. Operating revenues increased $198 million in t he three months ended March 31, 2021 compared with the 2020 period primarily due to higher purchased power expenses ($119 million), higher fuel expenses ($15 million) and an increase in revenues from the electric rate plan ($54 million).  55 Purchased power expenses increased $119 million in the three months ended March 31, 2021 compared with the 2020 period due to higher purchased volumes ($70 million) and unit costs ($49 million). `

## glm_base_05 | arm=glm_base | task=51 | c4 (derived)
- **Denial codes:** `['UNGROUNDED_TERM']`
- **Missing terms:** `['Out-of-plan DUCs', '7']`
- **Derivation:** `ok=True` | `ok`
- **Claim text:** Out-of-plan DUCs represent approximately 7% of the 123 gross drilled-but-not-completed wells at December 31, 2024 (9 / 123).
- **Anchor 1** (`EXACT`, `sec_SM_10-K_2025-02-20_0::c0108`): `Wells drilled but not completed at December 31, 2024 | 40 | 29 | 35 | 35 | 48 | 38 | 123 | 102`
  - Chunk snippet: `focused on delineating and developing the Lower Green River and Wasatch formations. The table below provides a summary of changes in our drilled but not completed well count and current year drilling, completion, and acquisition activity in our operated programs for the year ended December 31, 2024:  Midland Basin | South Texas (1) | Uinta Basin | Total  Gross | Net | Gross | Net | Gross | Net | Gross | Net  Wells drilled but not completed at December 31, 2023 | 39 | 29 | 37 | 37 | — | — | 76 | `

## glm_base_06 | arm=glm_base | task=41 | c6 (extracted)
- **Denial codes:** `['UNGROUNDED_TERM']`
- **Missing terms:** `['Nordic Bond']`
- **Claim text:** The Nordic Bonds contain financial covenants including a maximum leverage ratio of 3.5x, a minimum asset coverage ratio of 1.20 to 1.00, minimum book equity of $500 million, and minimum liquidity of 25% of outstanding bonds; the Company was in compliance with all Nordic Bond covenants as of June 30, 2026.
- **Anchor 1** (`WHITESPACE_ONLY`, `sec_DEC_10-Q_2026-08-05_1::c0043`): `Additionally, the Nordic Bonds contain the following financial covenants (i) the leverage ratio shall not exceed
3.5
x, (ii) the asset
coverage ratio shall not be less than
1.20
to 1.00, (iii) book equity shall not be le`
  - Chunk snippet: `o meet certain production metrics, certain change of control and management services agreement termination events, and non- compliance with hedging requirements, as applicable. The ABS Notes and Nordic Bonds are subject to customary events of default, which may include, as applicable, non-payment of  required interest, principal, or other amounts due, failure to comply with covenants within specified time frames, certain bankruptcy  events, breaches of specified representations and warranties, f`
- **Anchor 2** (`WHITESPACE_ONLY`, `sec_DEC_10-Q_2026-08-05_1::c0043`): `As of
June 30, 2026
, the Company was
in compliance
with all covenants related to the
ABS Notes and Nordic Bonds.`
  - Chunk snippet: `o meet certain production metrics, certain change of control and management services agreement termination events, and non- compliance with hedging requirements, as applicable. The ABS Notes and Nordic Bonds are subject to customary events of default, which may include, as applicable, non-payment of  required interest, principal, or other amounts due, failure to comply with covenants within specified time frames, certain bankruptcy  events, breaches of specified representations and warranties, f`

## glm_base_07 | arm=glm_base | task=37 | c13 (extracted)
- **Denial codes:** `['UNGROUNDED_TERM']`
- **Missing terms:** `['100']`
- **Claim text:** The performance graph shows $100 invested at the October 2018 IPO was worth $1,009.00 at 12/31/2020 but only $252.00 at 9/30/2022, illustrating equity-window volatility relevant to financing risk.
- **Anchor 1** (`EXACT`, `sec_TWST_10-K_2022-11-28_0::c0115`): `Twist Bioscience Corporation | $ | 1,009.00 | $ | 885.00 | $ | 952.00 | $ | 879.00 | $ | 553.00 | $ | 353.00 | $ | 250.00 | $ | 252.00`
  - Chunk snippet: ` 166.00 | $ | 207.00 | $ | 171.00 | $ | 150.00 | $ | 218.00 | $ | 324.00 | $ | 400.00  Nasdaq Composite Index | 91.00 | 106.00 | 110.00 | 109.00 | 123.00 | 105.00 | 138.00 | 153.00  Nasdaq Biotechnology Index | 93.00 | 107.00 | 105.00 | 95.00 | 116.00 | 104.00 | 131.00 | 130.00  46 Table of Contents  12/31/2020 | 3/31/2021 | 6/30/2021 | 9/30/2021 | 12/31/2021 | 3/31/2022 | 6/30/2022 | 9/30/2022  Twist Bioscience Corporation | $ | 1,009.00 | $ | 885.00 | $ | 952.00 | $ | 879.00 | $ | 553.00 | $ |`

## glm_base_08 | arm=glm_base | task=28 | c21 (derived)
- **Denial codes:** `['UNGROUNDED_TERM']`
- **Missing terms:** `['62,836']`
- **Derivation:** `ok=True` | `ok`
- **Claim text:** The 9M 2021 working-capital drag totaled $18,036 thousand, so the year-over-year deterioration in working-capital cash consumption was $62,836 thousand.
- **Anchor 1** (`EXACT`, `sec_HALO_10-Q_2022-11-08_0::c0009`): `Inventories | ( 14,536 ) | 5,152`
  - Chunk snippet: `omprehensive income:  Unrealized gain (loss) on marketable securities | 182 | 8 | ( 1,257 ) | ( 76 )  Foreign currency translation adjustment | ( 1 ) | — | 1 | 15  Unrealized gain on foreign currency | — | 2 | 40 | 25  Total comprehensive income | $ | 61,815 | $ | 216,597 | $ | 143,211 | $ | 335,904  See accompanying notes to condensed consolidated financial statements. 8 HALOZYME THERAPEUTICS, INC. CONDENSED CONSOLIDATED STATEMENTS OF CASH FLOWS (Unaudited) (In thousands)  Nine Months Ended Sep`

## glm_base_09 | arm=glm_base | task=28 | c9 (extracted)
- **Denial codes:** `['UNGROUNDED_TERM']`
- **Missing terms:** `['Antares']`
- **Claim text:** The Antares acquisition consumed $999,120 thousand net of cash acquired in 9M 2022.
- **Anchor 1** (`EXACT`, `sec_HALO_10-Q_2022-11-08_0::c0009`): `Acquisitions of business, net of cash acquired | ( 999,120 ) | —`
  - Chunk snippet: `omprehensive income:  Unrealized gain (loss) on marketable securities | 182 | 8 | ( 1,257 ) | ( 76 )  Foreign currency translation adjustment | ( 1 ) | — | 1 | 15  Unrealized gain on foreign currency | — | 2 | 40 | 25  Total comprehensive income | $ | 61,815 | $ | 216,597 | $ | 143,211 | $ | 335,904  See accompanying notes to condensed consolidated financial statements. 8 HALOZYME THERAPEUTICS, INC. CONDENSED CONSOLIDATED STATEMENTS OF CASH FLOWS (Unaudited) (In thousands)  Nine Months Ended Sep`

## glm_base_10 | arm=glm_base | task=128 | c1 (extracted)
- **Denial codes:** `['UNGROUNDED_TERM']`
- **Missing terms:** `['228.5']`
- **Claim text:** For the nine months ended September 26, 2025, UCT reported a net loss of $171.0M while generating positive operating cash flow of $57.5M, a divergence of $228.5M.
- **Anchor 1** (`EXACT`, `sec_UCTT_10-Q_2026-10-28_0::c0004`): `Net income (loss) | $ | 37.8 | $ | ( 171.0 )`
  - Chunk snippet: `ths Ended  September 25, 2026 | September 26, 2025 | September 25, 2026 | September 26, 2025  (In millions)  Net income (loss) | $ | 40.8 | $ | ( 8.1 ) | $ | 37.8 | $ | ( 171.0 )  Other comprehensive income (loss):  Change in cumulative translation adjustment, net of tax | 14.7 | ( 4.4 ) | 8.7 | 5.6  Change in pension net actuarial gain (loss), net of tax | ( 0.1 ) | — | 0.2 | —  Total other comprehensive income (loss) | 14.6 | ( 4.4 ) | 8.9 | 5.6  Comprehensive income (loss) | 55.4 | ( 12.5 ) |`
- **Anchor 2** (`EXACT`, `sec_UCTT_10-Q_2026-10-28_0::c0004`): `Net cash provided by (used in) operating activities | ( 116.7 ) | 57.5`
  - Chunk snippet: `ths Ended  September 25, 2026 | September 26, 2025 | September 25, 2026 | September 26, 2025  (In millions)  Net income (loss) | $ | 40.8 | $ | ( 8.1 ) | $ | 37.8 | $ | ( 171.0 )  Other comprehensive income (loss):  Change in cumulative translation adjustment, net of tax | 14.7 | ( 4.4 ) | 8.7 | 5.6  Change in pension net actuarial gain (loss), net of tax | ( 0.1 ) | — | 0.2 | —  Total other comprehensive income (loss) | 14.6 | ( 4.4 ) | 8.9 | 5.6  Comprehensive income (loss) | 55.4 | ( 12.5 ) |`

## glm_base_11 | arm=glm_base | task=108 | c9 (extracted)
- **Denial codes:** `['UNGROUNDED_TERM']`
- **Missing terms:** `['7']`
- **Claim text:** The amended and restated master license agreement (effective August 7, 2026) retains the 3% license fee and adds annual financial incentives from YUM over the next twelve years tied to KFC China system sales growth targets.
- **Anchor 1** (`EXACT`, `sec_YUMC_10-Q_2026-08-10_1::c0044`): `will have the opportunity to earn certain annual financial incentives over the next twelve years from YUM based on the achievement of specified system sales growth targets for KFC China`
  - Chunk snippet: `and the Company during the 30 trading days after the separation. Such a settlement could be significant and have a material adverse effect on our results of operations and our financial condition. At the inception of the tax indemnity being provided to YUM, the fair value of the non-contingent obligation to stand ready to perform was insignificant and the liability for the contingent obligation to make payment was not probable or estimable.  Legal Proceedings  The Company is subject to various l`

## glm_base_12 | arm=glm_base | task=27 | c4 (derived)
- **Denial codes:** `['UNGROUNDED_TERM']`
- **Missing terms:** `['2023']`
- **Derivation:** `ok=True` | `ok; ok`
- **Claim text:** Annualizing the 9M 2021 operating cash burn yields approximately $47.2 million, implying roughly 6.3 years of runway on the $297.2 million cash balance at a constant burn rate — well beyond the claimed second half of 2023.
- **Anchor 1** (`EXACT`, `sec_DAWN_10-Q_2021-11-08_1::c0008`): `Net cash used in operating activities | ( 35,370 | ) | ( 7,551 | )`
  - Chunk snippet: `170 | $ | — | $ | ( 14,319 | ) | $ | ( 12,149 | )  Issuance of incentive shares | — | — | — | — | — | 21,419 | — | — | — | —  Share-based compensation expenses | — | — | — | — | — | — | 57 | — | — | 57  Net loss attributable to noncontrolling interests | — | — | ( 649 | ) | — | — | — | — | — | — | —  Net loss attributable to common members/ stockholders | — | — | — | — | — | — | — | — | ( 1,760 | ) | ( 1,760 | )  Balance at June 30, 2020 | 12,502,752 | $ | 30,504 | $ | 4,381 | 6,035,869 | $ | 2,`
- **Anchor 2** (`EXACT`, `sec_DAWN_10-Q_2021-11-08_1::c0055`): `As of September 30, 2021, we had an accumulated deficit of $105.5 million and $297.2 million in cash and cash equivalents.`
  - Chunk snippet: ` of the Series A redeemable convertible preferred shares financing. As of December 31, 2020, the derivative tranche liability was settled and there was no such expense recognized during the nine months ended September 30, 2021.  Exchange of redeemable noncontrolling interest shares – deemed dividend  In May 2021, we exchanged Takeda’s redeemable noncontrolling interest shares in our subsidiary, DOT-1 Therapeutics Inc., for common stock of Day One Biopharmaceuticals, Inc. which resulted in accoun`

## glm_base_13 | arm=glm_base | task=110 | c16 (derived)
- **Denial codes:** `['ARITHMETIC_MISMATCH', 'UNGROUNDED_TERM']`
- **Missing terms:** `['7.96', '8.69', '197.0']`
- **Derivation:** `ok=False` | `ungrounded_operands: b=0.0796, d=0.0869`
- **Claim text:** Using the question-provided (unverified) all-in rates of 7.96% on the $1,940 million Term Loan B and 8.69% on the $490 million Term Loan B-2, estimated annual term loan interest is approximately $197.0 million.
- **Anchor 1** (`EXACT`, `sec_RH_10-Q_2024-12-12_1::c0077`): `As of November 2, 2024, we had $1,940 million outstanding under the Term Loan Credit Agreement.`
  - Chunk snippet: `s to interest rate increases and fluctuations. Our ability to make interest payments or to refinance any of our indebtedness to manage such interest rates may be limited or negatively affected by credit market conditions, macroeconomic trends and other risks . Credit Facilities and Debt Arrangements We amended and restated the ABL Credit Agreement in July 2021, which provides an asset based credit facility with an initial availability of up to $600 million, of which $10 million is available to R`
- **Anchor 2** (`EXACT`, `sec_RH_10-Q_2024-12-12_1::c0078`): `As of November 2, 2024, we had $490 million outstanding under the Amended Term Loan Credit Agreement.`
  - Chunk snippet: ` maturity date of October 20, 2028. As of November 2, 2024, we had $1,940 million outstanding under the Term Loan Credit Agreement. We are required to make quarterly principal payments of $5.0 million with respect to Term Loan B. In May 2022, we entered into an incremental term debt financing (the “ Term Loan B-2”) in an aggregate principal amount equal to $500 million by means of an amendment to the Term Loan Credit Agreement with RHI as the borrower, Bank of America, N.A. as administrative age`

## glm_base_14 | arm=glm_base | task=91 | c4 (derived)
- **Denial codes:** `['ARITHMETIC_MISMATCH', 'UNGROUNDED_TERM']`
- **Missing terms:** `['1.42', '19.7', '58.6']`
- **Derivation:** `ok=False` | `ok; ungrounded_operands: lit0=19.7; ok; ungrounded_operands: lit0=19.7, lit1=19.7`
- **Claim text:** Debt-to-equity was approximately 1.31x (18.2/13.9), or approximately 1.42x including operating lease liabilities (19.7/13.9); debt-to-total-capitalization was approximately 56.7% (58.6% including operating leases).
- **Anchor 1** (`EXACT`, `sec_EQIX_10-Q_2025-04-30_0::c0129`): `our total indebtedness (inclusive of finance lease liabilities and gross of debt issuance costs and debt discounts) was approximately $18.2 billion, our stockholders' equity was $13.9 billion`
  - Chunk snippet: `ntingencies, if they were to occur, could make it difficult for us to realize expected or reasonable returns on these investments. Risks Related to Our Capital Needs and Capital Strategy Our substantial debt could adversely affect our cash flows and limit our flexibility to raise additional capital. We have a significant amount of debt and may need to incur additional debt to support our growth. Additional debt may also be incurred to fund future acquisitions, any future special distributions, r`

## glm_base_15 | arm=glm_base | task=10 | c7 (derived)
- **Denial codes:** `['UNGROUNDED_TERM']`
- **Missing terms:** `['HFI', 'HFS', 'FVO', '680']`
- **Derivation:** `ok=True` | `ok; ok; ok; ok`
- **Claim text:** IS CRE total exposure (HFI+HFS+FVO) fell $1,391M from $10,694M to $9,303M; Retail was nearly eliminated (total exposure down $1,512M from $2,076M to $564M, with LC down from $971M to $4M) while Industrial grew $986M (from $2,735M to $3,721M) and Office declined $680M but remains $2,275M, ~24.5% of the book.
- **Anchor 1** (`EXACT`, `sec_MS_10-K_2026-02-19_0::c0182`): `Industrial | $ | 3,603 | $ | 118 | $ | 3,721 | $ | 2,610 | $ | 125 | $ | 2,735`
  - Chunk snippet: ` for Investment  At December 31, 2025  $ in millions | Loans | Lending Commitments | Total  Corporate | $ | 7,277 | $ | 119,390 | $ | 126,667  Secured lending facilities | 69,149 | 26,947 | 96,096  Commercial real estate | 8,039 | 353 | 8,392  Securities-based lending and Other | 3,780 | 938 | 4,718  Total, before ACL | $ | 88,245 | $ | 147,628 | $ | 235,873  ACL | $ | (764) | $ | (780) | $ | (1,544)  At December 31, 2024  $ in millions | Loans | Lending Commitments | Total  Corporate | $ | 6,88`
- **Anchor 2** (`EXACT`, `sec_MS_10-K_2026-02-19_0::c0182`): `Office | 2,143 | 132 | 2,275 | 2,846 | 109 | 2,955`
  - Chunk snippet: ` for Investment  At December 31, 2025  $ in millions | Loans | Lending Commitments | Total  Corporate | $ | 7,277 | $ | 119,390 | $ | 126,667  Secured lending facilities | 69,149 | 26,947 | 96,096  Commercial real estate | 8,039 | 353 | 8,392  Securities-based lending and Other | 3,780 | 938 | 4,718  Total, before ACL | $ | 88,245 | $ | 147,628 | $ | 235,873  ACL | $ | (764) | $ | (780) | $ | (1,544)  At December 31, 2024  $ in millions | Loans | Lending Commitments | Total  Corporate | $ | 6,88`
- **Anchor 3** (`EXACT`, `sec_MS_10-K_2026-02-19_0::c0182`): `Retail | 560 | 4 | 564 | 1,105 | 971 | 2,076`
  - Chunk snippet: ` for Investment  At December 31, 2025  $ in millions | Loans | Lending Commitments | Total  Corporate | $ | 7,277 | $ | 119,390 | $ | 126,667  Secured lending facilities | 69,149 | 26,947 | 96,096  Commercial real estate | 8,039 | 353 | 8,392  Securities-based lending and Other | 3,780 | 938 | 4,718  Total, before ACL | $ | 88,245 | $ | 147,628 | $ | 235,873  ACL | $ | (764) | $ | (780) | $ | (1,544)  At December 31, 2024  $ in millions | Loans | Lending Commitments | Total  Corporate | $ | 6,88`
- **Anchor 4** (`EXACT`, `sec_MS_10-K_2026-02-19_0::c0182`): `Total | $ | 8,902 | $ | 401 | $ | 9,303 | $ | 9,339 | $ | 1,355 | $ | 10,694`
  - Chunk snippet: ` for Investment  At December 31, 2025  $ in millions | Loans | Lending Commitments | Total  Corporate | $ | 7,277 | $ | 119,390 | $ | 126,667  Secured lending facilities | 69,149 | 26,947 | 96,096  Commercial real estate | 8,039 | 353 | 8,392  Securities-based lending and Other | 3,780 | 938 | 4,718  Total, before ACL | $ | 88,245 | $ | 147,628 | $ | 235,873  ACL | $ | (764) | $ | (780) | $ | (1,544)  At December 31, 2024  $ in millions | Loans | Lending Commitments | Total  Corporate | $ | 6,88`

## ultramarine_01 | arm=ultramarine | task=9 | c4 (extracted)
- **Denial codes:** `['UNGROUNDED_TERM']`
- **Missing terms:** `['Firm']`
- **Claim text:** The Firm attributes the increase in wholesale net charge-offs primarily to C&I, including Healthcare and Technology, Media, and Telecommunications, plus estimated losses from apparent borrower fraud in certain secured lending facilities.
- **Anchor 1** (`EXACT`, `sec_JPM_10-Q_2025-11-04_0::c0117`): `Wholesale net charge-offs increased for the three and nine months ended September 30, 2025, compared to the same periods in the prior year, primarily due to increases in Commercial and industrial, including in the Health`
  - Chunk snippet: `nce | $ | 4,911 | $ | 2,714  Additions | 4,194 | 3,937  Reductions:  Paydowns and other | 1,315 | 1,381  Gross charge-offs | 1,014 | 640  Returned to performing status | 1,136 | 208  Sales | 134 | 60  Total reductions | 3,599 | 2,289  Net changes | 595 | 1,648  Ending balance | $ | 5,506 | $ | 4,362  The following table presents net charge-offs/recoveries, which are defined as gross charge-offs less recoveries, for the three and nine months ended September 30, 2025 and 2024. The amounts in the t`

## ultramarine_02 | arm=ultramarine | task=22 | c3 (derived)
- **Denial codes:** `['ARITHMETIC_MISMATCH', 'UNGROUNDED_TERM']`
- **Missing terms:** `['125,004,009.86']`
- **Derivation:** `ok=False` | `ungrounded_operands: lit0=125004009.86`
- **Claim text:** Implied total issuance costs of the April 2022 follow-on equal gross proceeds of $125,004,009.86 minus net proceeds of ~$117.3 million ≈ $7.70 million, consistent with the disclosed ~$7.7 million.
- **Anchor 1** (`EXACT`, `sec_CRNX_10-Q_2022-05-12_0::c0063`): `Net proceeds from the offering were approximately $117.3 million, after underwriting discounts and commissions and estimated offering costs of approximately $7.7 million.`
  - Chunk snippet: `purchased shares in the Private Placement. The securities may be offered from time to time, separately or together, directly by us, by selling security holders, or through underwriters, dealers or agents at amounts, prices, interest rates and other terms to be determined at the time of the offering.  On October 21, 2021, we completed an underwritten follow-on offering of 8,712,400 shares of our common stock at a price to the public of $19.80 per share. Proceeds from the offering were approximate`

## ultramarine_03 | arm=ultramarine | task=37 | c11 (derived)
- **Denial codes:** `['ARITHMETIC_MISMATCH', 'UNGROUNDED_TERM']`
- **Missing terms:** `['226.242', '2.23']`
- **Derivation:** `ok=False` | `ungrounded_operands: b=124.385`
- **Claim text:** Bear-case runway: if capex persists at the FY2022 level ($101.857M), total burn of ~$226.242M/year implies approximately 2.23 years (~27 months) of runway.
- **Anchor 1** (`EXACT`, `sec_TWST_10-K_2022-11-28_0::c0154`): `Purchases of property and equipment | ( 101,857 ) | ( 27,061 ) | ( 9,868 )`
  - Chunk snippet: `5 ) | ( 112,244 ) | ( 142,255 )  Cash flows from investing activities  Purchases of property and equipment | ( 101,857 ) | ( 27,061 ) | ( 9,868 )  Business acquisition, net of cash acquired | ( 8,160 ) | ( 483 ) | —  Deconsolidation of cash and cash equivalent relating to Revelar | ( 5,755 ) | — | —  Purchases of investments | ( 217,639 ) | ( 58,795 ) | ( 202,882 )  Proceeds from maturity of investments | 100,481 | 242,494 | 98,100  Net cash provided by (used in) investing activities | ( 232,930`

## ultramarine_04 | arm=ultramarine | task=37 | c15 (extracted)
- **Denial codes:** `['UNGROUNDED_TERM']`
- **Missing terms:** `['Ernst', 'Young']`
- **Claim text:** Ernst & Young issued an adverse opinion on the effectiveness of Twist's internal control over financial reporting as of September 30, 2022, citing a material weakness.
- **Anchor 1** (`EXACT`, `sec_TWST_10-K_2022-11-28_0::c0145`): `and our report dated November 28, 2022 expressed an adverse opinion thereon.`
  - Chunk snippet: `formance. We regularly review our exposure and may, as part of this review, make changes to it. 62 Table of Contents Item 8. Consolidated financial statements and supplementary data INDEX TO CONSOLIDATED FINANCIAL STATEMENTS  Report of Independent Registered Public Accounting Firm - PCAOB ID 42 | 64  Report of Independent Registered Public Accounting Firm - PCAOB ID 238 | 66  Consolidated Balance Sheets | 67  Consolidated Statements of Operations and Comprehensive Loss | 68  Consolidated Stateme`

## ultramarine_05 | arm=ultramarine | task=90 | c16 (derived)
- **Denial codes:** `['UNGROUNDED_TERM']`
- **Missing terms:** `['20']`
- **Derivation:** `ok=True` | `ok`
- **Claim text:** Derived: Accrued expenses increased $2,822,539 during the nine months ($2,849,250 at 9/30/20 less $26,711 at 12/31/19), matching the cash-flow statement's accrued-expenses change; the entire build-up occurred in Q3 since the balance was $0 at 6/30/20.
- **Anchor 1** (`EXACT`, `sec_PRCH_10-Q_2020-11-04_0::c0002`): `Accrued expenses | 2,849,250 | 26,711`
  - Chunk snippet: `he nine months ended September 30, 2020 (Unaudited); and for the period from July 31, 2019 (date of inception) through September 30, 2019 | 4  Notes to Condensed Financial Statements (Unaudited) | 5  Item 2. | Management’s Discussion and Analysis of Financial Condition and Results of Operations | 18  Item 3. | Quantitative and Qualitative Disclosures About Market Risk | 24  Item 4. | Controls and Procedures | 24  PART II. OTHER INFORMATION | 25  Item 1. | Legal Proceedings | 25  Item 1A. | Risk `
- **Anchor 2** (`EXACT`, `sec_PRCH_10-Q_2020-11-04_0::c0005`): `Accrued expenses | 2,822,539 | 8,000`
  - Chunk snippet: `udited)  For the nine months ended September 30, 2020 | For the period from July 31, 2019 (date of inception) through September 30, 2019  Cash Flows from Operating Activities:  Net loss | $ | (2,773,892 | ) | $ | (8,000 | )  Adjustments to reconcile net loss to net cash used in operating activities:  Gain on investments, dividends and interest, held in the Trust Account | (1,004,649 | ) | -  Changes in operating assets and liabilities:  Prepaid expenses | (109,612 | ) | -  Accounts payable | 31,`

## ultramarine_06 | arm=ultramarine | task=100 | c1 (extracted)
- **Denial codes:** `['ANCHOR_NOT_FOUND']`
- **Missing terms:** `[]`
- **Claim text:** BPLP repaid $850.0 million of 3.200% senior notes at maturity on January 15, 2025, funded with available cash and proceeds from the August 2024 offering of 5.750% senior notes due 2035, at a repayment price of approximately $863.6 million including ~$13.6 million accrued interest.
- **Anchor 1** (`NOT_FOUND`, `sec_BXP_10-K_2026-02-27_0::c0281`): `On January 15, 2025, BPLP repaid $
850.0
million in aggregate principal amount of its
3.200
% senior notes due January 15, 2025. The repayment was completed with available cash and the proceeds from BPLP's August 2024 of`
  - Chunk snippet: `7 Year Unsecured Senior Notes | 6.500 | % | 6.619 | % | 750,000 | January 15, 2034  10 Year Unsecured Senior Notes | 5.750 | % | 5.842 | % | 850,000 | January 15, 2035  Total principal | 9,850,000  Less:  Net unamortized discount | 8,371  Deferred financing costs, net | 35,529  Total | $ | 9,806,100  _______________ (1) Yield on issuance date including the effects of discounts on the notes, settlements of interest rate contracts and the amortization of financing costs. (2) No principal amounts a`

## ultramarine_07 | arm=ultramarine | task=93 | c10 (extracted)
- **Denial codes:** `['ANCHOR_NOT_FOUND', 'UNGROUNDED_TERM']`
- **Missing terms:** `['1']`
- **Claim text:** Within valuation inputs and assumptions, the composition inverted: 1H 2019 had $(94,575) thousand from interest/prepayment rates offset by +$39,401 thousand discount rates and +$47,262 thousand other factors, while 1H 2020 had +$44,043 thousand from interest/prepayment rates but $(109,230) thousand other factors and $(12,744) thousand discount rates.
- **Anchor 1** (`NOT_FOUND`, `sec_RITM_10-Q_2020-07-27_0::c0165`): `Changes in interest rates and prepayment rates | $ | ( 37,765 ) | $ | ( 43,221 ) | $ | 5,456 | $ | 44,043 | $ | ( 94,575 ) | $ | 138,618`
  - Chunk snippet: `$ | 352 | $ | (7,465) | $ | 7,817  Changes in discount rates | — | — | — | (743) | 3,171 | (3,914)  Changes in other factors | (1,718) | (771) | (947) | (2,118) | 3,630 | (5,748)  Total | $ | (2,052) | $ | (3,276) | $ | 1,224 | $ | (2,509) | $ | (664) | $ | (1,845)  Three months ended June 30,  2020  compared to the three months ended June 30, 2019. The change in fair value of investments in excess mortgage servicing rights, equity method investees during the three months ended June 30, 2020 was`
- **Anchor 2** (`NOT_FOUND`, `sec_RITM_10-Q_2020-07-27_0::c0166`): `Changes in discount rates | — | 5,470 | ( 5,470 ) | ( 12,744 ) | 39,401 | ( 52,145 )`
  - Chunk snippet: `  Changes in discount rates | — | 5,470 | (5,470) | (12,744) | 39,401 | (52,145)  Changes in other factors | (6,556) | 22,901 | (29,457) | (109,230) | 47,262 | (156,492)  Total | $ | (44,321) | $ | (14,850) | $ | (29,471) | $ | (77,931) | $ | (7,912) | $ | (70,019)  Three months ended June 30,  2020  compared to the three months ended June 30, 2019. The change in fair value of investments in MSR financing receivables decreased $66.1 million during the three months ended June 30, 2020 compared to`
- **Anchor 3** (`NOT_FOUND`, `sec_RITM_10-Q_2020-07-27_0::c0166`): `Changes in other factors | ( 6,556 ) | 22,901 | ( 29,457 ) | ( 109,230 ) | 47,262 | ( 156,492 )`
  - Chunk snippet: `  Changes in discount rates | — | 5,470 | (5,470) | (12,744) | 39,401 | (52,145)  Changes in other factors | (6,556) | 22,901 | (29,457) | (109,230) | 47,262 | (156,492)  Total | $ | (44,321) | $ | (14,850) | $ | (29,471) | $ | (77,931) | $ | (7,912) | $ | (70,019)  Three months ended June 30,  2020  compared to the three months ended June 30, 2019. The change in fair value of investments in MSR financing receivables decreased $66.1 million during the three months ended June 30, 2020 compared to`
- **Anchor 4** (`NOT_FOUND`, `sec_RITM_10-Q_2020-07-27_0::c0166`): `Total | $ | ( 44,321 ) | $ | ( 14,850 ) | $ | ( 29,471 ) | $ | ( 77,931 ) | $ | ( 7,912 ) | $ | ( 70,019 )`
  - Chunk snippet: `  Changes in discount rates | — | 5,470 | (5,470) | (12,744) | 39,401 | (52,145)  Changes in other factors | (6,556) | 22,901 | (29,457) | (109,230) | 47,262 | (156,492)  Total | $ | (44,321) | $ | (14,850) | $ | (29,471) | $ | (77,931) | $ | (7,912) | $ | (70,019)  Three months ended June 30,  2020  compared to the three months ended June 30, 2019. The change in fair value of investments in MSR financing receivables decreased $66.1 million during the three months ended June 30, 2020 compared to`

## ultramarine_08 | arm=ultramarine | task=33 | c5 (derived)
- **Denial codes:** `['ARITHMETIC_MISMATCH', 'UNGROUNDED_TERM']`
- **Missing terms:** `['3,413,280', '31,248,717']`
- **Derivation:** `ok=False` | `ungrounded_operands: lit2=3413280.0`
- **Claim text:** Fully diluted pre-IPO share count attributable to pre-IPO holders as of March 31, 2021: 1,226,977 common + 26,608,460 preferred-conversion common + 3,413,280 estimated options = 31,248,717 shares.
- **Anchor 1** (`EXACT`, `sec_JANX_10-Q_2021-08-10_1::c0005`): `Balance at March 31, 2021 | 12,733,569 | $ | 77,346 | 1,226,977 | $ | 1 | $ | 251 | $ | — | $ | ( 17,023 | ) | $ | ( 16,771 | )`
  - Chunk snippet: `3 | )  Balance at June 30, 2020 | 5,782,492 | $ | 17,131 | 916,550 | $ | 1 | $ | 18 | $ | — | $ | ( 11,828 | ) | $ | ( 11,809 | )  See accompanying notes.  3  Table of Contents  Janux Therapeutics, Inc.  Unaudited Condensed Statements of Convertible Preferred Stock and Stockholders’ Equity (Deficit)  For the Three Months Ended June 30, 2021 and 2020  (in thousands, except share data)  Convertible Preferred Stock | Common Stock | Additional Paid-in | Accumulated Other Comprehensive Income | Accum`
- **Anchor 2** (`EXACT`, `sec_JANX_10-Q_2021-08-10_1::c0005`): `Conversion of convertible preferred stock to common stock in connection with initial public offering | ( 20,771,642 | ) | ( 202,171 | ) | 26,608,460 | 27 | 202,144 | — | — | 202,171`
  - Chunk snippet: `3 | )  Balance at June 30, 2020 | 5,782,492 | $ | 17,131 | 916,550 | $ | 1 | $ | 18 | $ | — | $ | ( 11,828 | ) | $ | ( 11,809 | )  See accompanying notes.  3  Table of Contents  Janux Therapeutics, Inc.  Unaudited Condensed Statements of Convertible Preferred Stock and Stockholders’ Equity (Deficit)  For the Three Months Ended June 30, 2021 and 2020  (in thousands, except share data)  Convertible Preferred Stock | Common Stock | Additional Paid-in | Accumulated Other Comprehensive Income | Accum`

## ultramarine_09 | arm=ultramarine | task=116 | c8 (derived)
- **Denial codes:** `['UNGROUNDED_TERM']`
- **Missing terms:** `['1,116']`
- **Derivation:** `ok=True` | `ok; ok`
- **Claim text:** The ending reserve grew $163M, or approximately 17.1%, from $953M to $1,116M over the three-year period.
- **Anchor 1** (`EXACT`, `sec_LOW_10-K_2022-03-21_0::c0139`): `Self-insurance liabilities | 953 | 1,711 | ( 1,560 ) | 4 | 1,104`
  - Chunk snippet: `40 | 3 | — | 601  Self-insurance liabilities | 1,104 | 1,568 | ( 1,579 ) | 4 | 1,093  Reserve for exit activities | 88 | — | ( 19 ) | 69  January 31, 2020:  Reserve for loss on obsolete inventory | $ | 78 | $ | 27 | 1 | $ | — | $ | 105  Reserve for inventory shrinkage | 222 | 533 | ( 511 ) | 2 | 244  Reserve for sales returns | 194 | — | — | 194  Deferred tax valuation allowance | 569 | — | ( 8 ) | 3 | 561  Self-insurance liabilities | 953 | 1,711 | ( 1,560 ) | 4 | 1,104  Reserve for exit activi`

## ultramarine_10 | arm=ultramarine | task=102 | c10 (derived)
- **Denial codes:** `['UNGROUNDED_TERM']`
- **Missing terms:** `['17,749']`
- **Derivation:** `ok=True` | `ok; ok; ok; ok; ok`
- **Claim text:** Derived H1 post-provision NII: H1 2020 = $17,598K − $13,974K = $3,624K; H1 2021 = $59,638K − $9,032K − $23,156K = $27,450K; growth of $23,826 thousand, of which ~$17,749K (~75%) is attributable to the provision swing rather than pre-provision performance.
- **Anchor 1** (`EXACT`, `sec_RC_10-Q_2021-11-05_1::c0145`): `Net interest income after provision for loan losses | | $ | 8,346 | | $ | 17,598 | | $ | 820`
  - Chunk snippet: `3,987 | | $ | 5,317,510  62  Table of Contents  | | | | | | | | | | | | | | | | | |  | Nine Months Ended September 30, 2020  | | | | SBC | | Small Business | | Residential Mortgage | | Corporate- | |  (In Thousands) | | Acquisitions | | Originations | | Lending | | Banking | | Other | | Consolidated  Interest income | | $ | 45,993 | | $ | 112,052 | | $ | 30,316 | | $ | 5,465 | | $ | — | | $ | 193,826  Interest expense | | | ( 32,871 ) | | | ( 72,476 ) | | | ( 21,766 ) | | | ( 5,778 ) | | | ( 1,2`
- **Anchor 2** (`EXACT`, `sec_RC_10-Q_2021-11-05_1::c0143`): `Net interest income after recovery of (provision for) loan losses | | $ | 6,427 | | $ | 13,974 | | $ | 1,919`
  - Chunk snippet: `061 )  Incentive fees – related party | | — | | | — | | | — | | | — | | | ( 3,061 ) | | ( 3,061 )  Loan servicing expense | | ( 4,829 ) | | | ( 7,968 ) | | | ( 468 ) | | | ( 7,814 ) | | | — | | ( 21,079 )  Transaction related expenses | | | — | | | — | | | — | | | — | | | ( 10,202 ) | | | ( 10,202 )  Other operating expenses | | ( 4,958 ) | | | ( 11,718 ) | | | ( 19,209 ) | | | ( 6,325 ) | | | ( 3,390 ) | | ( 45,600 )  Total non-interest expense | | $ | ( 12,019 ) | | $ | ( 34,991 ) | | $ | ( 47`
- **Anchor 3** (`EXACT`, `sec_RC_10-Q_2021-11-05_1::c0141`): `Net interest income before provision for loan losses | | $ | 17,713 | | $ | 59,638 | | $ | 50,606`
  - Chunk snippet: `pense | | | | | | | | | | | | | | | | | | |  Employee compensation and benefits | | — | | | ( 7,034 ) | | | ( 10,716 ) | | | ( 5,399 ) | | | ( 1,388 ) | | ( 24,537 ) |  Allocated employee compensation and benefits from related party | | ( 383 ) | | | — | | | — | | | — | | | ( 3,421 ) | | ( 3,804 ) |  Variable expenses on residential mortgage banking activities | | | — | | | — | | | — | | | ( 24,380 ) | | | — | | | ( 24,380 ) |  Professional fees | | ( 411 ) | | | ( 782 ) | | | ( 582 ) | | | ( 1,`
- **Anchor 4** (`EXACT`, `sec_RC_10-Q_2021-11-05_1::c0141`): `Recovery of (provision for) loan losses | | 2,405 | | | ( 9,032 ) | | | ( 461 )`
  - Chunk snippet: `pense | | | | | | | | | | | | | | | | | | |  Employee compensation and benefits | | — | | | ( 7,034 ) | | | ( 10,716 ) | | | ( 5,399 ) | | | ( 1,388 ) | | ( 24,537 ) |  Allocated employee compensation and benefits from related party | | ( 383 ) | | | — | | | — | | | — | | | ( 3,421 ) | | ( 3,804 ) |  Variable expenses on residential mortgage banking activities | | | — | | | — | | | — | | | ( 24,380 ) | | | — | | | ( 24,380 ) |  Professional fees | | ( 411 ) | | | ( 782 ) | | | ( 582 ) | | | ( 1,`
- **Anchor 5** (`EXACT`, `sec_RC_10-Q_2021-11-05_1::c0140`): `Net interest income after recovery of (provision for) loan losses | | $ | 8,220 | | $ | 23,156 | | $ | 22,206`
  - Chunk snippet: `nd other general corporate overhead expenses.  Results of business segments and all other. The tables below present reportable business segments, along with remaining unallocated amounts recorded within Corporate- Other.  | | | | | | | | | | | | | | | | | | |  | Three Months Ended September 30, 2021  | | | | | | | | Small | | Residential | | | | | | |  | | | | SBC | | Business | | Mortgage | | Corporate- | |  (In Thousands) | | Acquisitions | | Originations | | Lending | | Banking | | Other | | `

## ultramarine_11 | arm=ultramarine | task=116 | c4 (extracted)
- **Denial codes:** `['UNGROUNDED_TERM']`
- **Missing terms:** `['Deductions']`
- **Claim text:** Deductions in the Schedule II self-insurance line represent claim payments for self-insured claims.
- **Anchor 1** (`EXACT`, `sec_LOW_10-K_2022-03-21_0::c0139`): `Represents claim payments for self-insured claims.`
  - Chunk snippet: `40 | 3 | — | 601  Self-insurance liabilities | 1,104 | 1,568 | ( 1,579 ) | 4 | 1,093  Reserve for exit activities | 88 | — | ( 19 ) | 69  January 31, 2020:  Reserve for loss on obsolete inventory | $ | 78 | $ | 27 | 1 | $ | — | $ | 105  Reserve for inventory shrinkage | 222 | 533 | ( 511 ) | 2 | 244  Reserve for sales returns | 194 | — | — | 194  Deferred tax valuation allowance | 569 | — | ( 8 ) | 3 | 561  Self-insurance liabilities | 953 | 1,711 | ( 1,560 ) | 4 | 1,104  Reserve for exit activi`

## ultramarine_12 | arm=ultramarine | task=93 | c5 (derived)
- **Denial codes:** `['UNGROUNDED_TERM']`
- **Missing terms:** `['1']`
- **Derivation:** `ok=True` | `ok`
- **Claim text:** Net economic return (interest income plus change in fair value) for 1H 2020 was negative $43,506 thousand.
- **Anchor 1** (`EXACT`, `sec_RITM_10-Q_2020-07-27_0::c0042`): `Interest income, investments in MSR financing receivables | $ | 84,446 | $ | 110,503 | $ | 182,125 | $ | 212,409`
  - Chunk snippet: `NCIAL STATEMENTS (UNAUDITED)  June 30, 2020  (dollars in tables in thousands, except share data)  Servicing revenue, net recognized by New Residential related to its investments in MSRs was composed of the following:  Three Months Ended June 30, | Six Months Ended June 30,  2020 | 2019 | 2020 | 2019  Servicing fee revenue | $ | 332,376 | $ | 196,249 | $ | 660,498 | $ | 379,275  Ancillary and other fees | 18,198 | 52,813 | 50,336 | 92,550  Servicing fee revenue and fees | 350,574 | 249,062 | 710,`
- **Anchor 2** (`EXACT`, `sec_RITM_10-Q_2020-07-27_0::c0042`): `Change in fair value of investments in MSR financing receivables | $ | ( 121,520 ) | $ | ( 55,411 ) | $ | ( 225,631 ) | $ | ( 91,790 )`
  - Chunk snippet: `NCIAL STATEMENTS (UNAUDITED)  June 30, 2020  (dollars in tables in thousands, except share data)  Servicing revenue, net recognized by New Residential related to its investments in MSRs was composed of the following:  Three Months Ended June 30, | Six Months Ended June 30,  2020 | 2019 | 2020 | 2019  Servicing fee revenue | $ | 332,376 | $ | 196,249 | $ | 660,498 | $ | 379,275  Ancillary and other fees | 18,198 | 52,813 | 50,336 | 92,550  Servicing fee revenue and fees | 350,574 | 249,062 | 710,`

## ultramarine_13 | arm=ultramarine | task=88 | c6 (derived)
- **Denial codes:** `['UNGROUNDED_TERM']`
- **Missing terms:** `['26']`
- **Derivation:** `ok=True` | `ok`
- **Claim text:** Derived same-community NOI margin was approximately 28.79% in 2024, implying ~26 bps of year-over-year margin expansion.
- **Anchor 1** (`EXACT`, `sec_BKD_10-K_2026-02-19_0::c0099`): `Facility operating expense | $ | 1,863,451 | $ | 1,779,710 | $ | 83,741 | 4.7 | %`
  - Chunk snippet: `y attributable to the increase in resident fees and a $34.8 million decrease in cash facility operating lease payments due to acquisitions and dispositions of previously leased communities, partially offset by the increase in facility operating expense. 42 Operating Results - Senior Housing Segments The following table summarizes the operating results and data of our three senior housing segments (Independent Living, Assisted Living and Memory Care, and CCRCs) on a combined basis for the years e`

## ultramarine_14 | arm=ultramarine | task=37 | c14 (extracted)
- **Denial codes:** `['UNGROUNDED_TERM']`
- **Missing terms:** `['75']`
- **Claim text:** The cumulative stockholder return index fell from $1,009.00 (12/31/2020) to $252.00 (9/30/2022), a ~75% drawdown that raises the dilution cost of new equity issuance.
- **Anchor 1** (`EXACT`, `sec_TWST_10-K_2022-11-28_0::c0115`): `Twist Bioscience Corporation | $ | 1,009.00 | $ | 885.00 | $ | 952.00 | $ | 879.00 | $ | 553.00 | $ | 353.00 | $ | 250.00 | $ | 252.00`
  - Chunk snippet: ` 166.00 | $ | 207.00 | $ | 171.00 | $ | 150.00 | $ | 218.00 | $ | 324.00 | $ | 400.00  Nasdaq Composite Index | 91.00 | 106.00 | 110.00 | 109.00 | 123.00 | 105.00 | 138.00 | 153.00  Nasdaq Biotechnology Index | 93.00 | 107.00 | 105.00 | 95.00 | 116.00 | 104.00 | 131.00 | 130.00  46 Table of Contents  12/31/2020 | 3/31/2021 | 6/30/2021 | 9/30/2021 | 12/31/2021 | 3/31/2022 | 6/30/2022 | 9/30/2022  Twist Bioscience Corporation | $ | 1,009.00 | $ | 885.00 | $ | 952.00 | $ | 879.00 | $ | 553.00 | $ |`

## ultramarine_15 | arm=ultramarine | task=89 | c3 (extracted)
- **Denial codes:** `['UNGROUNDED_TERM']`
- **Missing terms:** `['TMTG']`
- **Claim text:** The only PIPE disclosed in the excerpts is TMTG's May 29, 2025 PIPE Financing of 55,857,181 shares for gross proceeds of $1,395,318.3 thousand, a transaction distinct from the DWAC de-SPAC PIPE referenced in the question.
- **Anchor 1** (`EXACT`, `sec_DJT_10-Q_2026-11-09_0::c0053`): `we sold an aggregate of 55,857,181 shares of our common stock, par value $0.0001 per share, for gross proceeds of $1,395,318.3 in a private placement (the “PIPE Financing”)`
  - Chunk snippet: `we have sold a cumulative total of 20,330,365 shares of our common stock for prices between $14.31 and $36.98 per share, pursuant to the terms of the SEPA. Proceeds of these equity sales under the terms of the SEPA were $449,874.6 (net of $513.5 of deferred offering costs).  PIPE & Convertible Notes  On May 29, 2025, we entered into an Indenture, providing $1,000,000.0 in 0.00% convertible senior secured notes due on May 29, 2028 (the “Notes”), unless earlier repurchased or converted. The Notes `
