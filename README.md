# Swiftcash-exchange
Bilingual (English/Hindi) MSME invoice-financing &amp; reverse-auction platform with Gradient Boosting credit underwriting, shell-ring fraud detection, and gTTS voice readouts.


### Live Links & Demo
* **Live Interactive App:** https://swiftcash-exchange-msxygw7qevcnnkma7ncmtl.streamlit.app/ 
* **30-Second Video Walkthrough:** https://youtu.be/rViVkB86SPI?si=-ieRIRqs_oe7zP_B

### Key Features
* **Partial-Payment & Working Capital Engine:** Calculates instant payouts on net unpaid invoice balances (`amount_usd - partial_paid_usd`) and lowers default risk when buyers make upfront deposits.
* **AI Underwriting & Fraud Guardrail:** Uses a `Scikit-Learn GradientBoostingClassifier` to score buyer default probability (`PD`) and automatically blocks suspicious circular-trade shell bills.
* **Second-Price Reverse Auction:** Simulates competing institutional investors bidding down seller financing fees (`APR`) below traditional bank rates.
* **Bilingual Accessibility:** Full English and Hindi (`JSON`) interface with one-tap `gTTS` audio payout summaries for small shopkeepers and suppliers.
