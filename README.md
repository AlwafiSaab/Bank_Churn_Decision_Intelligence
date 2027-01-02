# Bank Churn Decision Intelligence

**Which customers should a bank try to keep, when budget and team capacity are limited?**

This project turns churn predictions into a costed contact list, then tests how safe that decision is.

## The decision

| Base case (modelled) | Result |
|---|---|
| Customers to contact | 214 of 2,000 evaluated |
| Retention budget used | $50,000 of $50,000 |
| Relationship manager capacity | 100 of 100 |
| Expected net value | $133,598 |
| Gain over a fixed risk threshold (>0.70) | +$19,352 |
| Gain over ranking by churn probability | +$15,558 |

![Decision view](assets/v2_decision.png)

## How safe is it?

Results from 2,000 simulated scenarios:

| Scenario | Net value |
|---|---|
| Downside (P10) | $50,247 |
| Typical (P50) | $100,079 |
| Upside (P90) | $165,556 |

The typical simulated result is below the base case. Use both figures when planning.

The plan stays profitable while each of these, tested on its own, holds:

- Retention success is above 27.2% of the assumed level
- Customers stay longer than 0.82 years
- Deposit margin is above 0.3%

## How it works

1. **Predict:** XGBoost estimates calibrated churn risk.
2. **Value:** Each customer gets a lifetime value and a contact cost.
3. **Optimize:** PuLP selects customers within budget and capacity.
4. **Stress test:** Monte Carlo simulation and what-if sliders.
5. **Explain:** SHAP shows what drives each customer's risk score.

## Limitations

- All values are estimates from a portfolio prototype, not realised results.
- Retention lift and costs are assumed. An A/B test is needed to confirm them.
- A single 1.5% deposit margin is applied to all customers.
- What-if sliders replay the selected list. They do not rerun the optimizer.

## Run it

The dashboard needs the artifact bundle (`artifacts/` folder, not produced by this app).

```bash
pip install -U streamlit pandas numpy plotly
streamlit run DI_app.py
```

Version 1 (risk scoring and threshold view): [live demo](https://bankchurnintelligencedashboard-etftwpv3ei29almtwc4utd.streamlit.app/)

## Author

**Ahmed Al-Wafi**, Decision Intelligence Analyst
[LinkedIn](https://www.linkedin.com/in/ahmad-alwafi-saab/) | [GitHub](https://github.com/AlwafiSaab)
