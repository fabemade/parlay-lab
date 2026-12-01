# Dash Offer Check

A one-page calculator for deciding whether a DoorDash offer is worth accepting.
Open `index.html` in any browser; settings are saved in that browser.

It runs three checks on each offer:

1. **Net per hour ≥ goal**: (payout − car cost) ÷ real time, where real time is the
   offer's minutes + red-flag minutes (slow restaurant, shop & pay, apartments, parking)
   + the time to drive back to a busy area.
2. **Per mile ≥ minimum**: payout ÷ (offer miles + drive-back miles).
3. **Payout ≥ minimum pay.**

All pass → Take it. One fails but net/hr is within 85% of goal → Borderline. Else → Decline.
It also shows the lowest payout that would pass.

Car cost per mile = gas price ÷ MPG + a wear-and-depreciation allowance. Two car presets,
each with its own saved gas price, MPG and wear:

- 2021 VW Tiguan SE: regular gas, 23 MPG (EPA city, FWD), 18¢/mi wear
- 2025 Lexus RC 350: premium gas, 20 MPG (EPA city, RWD), 25¢/mi wear
