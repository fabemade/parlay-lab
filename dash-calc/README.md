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
It also shows the lowest payout that would pass, and an after-tax estimate using the
2026 IRS mileage rate (72.5¢/mi) and 15.3% self-employment tax.

Car cost per mile = gas price ÷ MPG + a wear-and-depreciation allowance (default 15¢/mi).
