# hear-lab compute

`vastai-rentals.csv`: one row per Vast.ai rental of the HEAR Lab team account (hear-lab/STANDARDS.md, "Rentals ledger"). Every figure is copied from the experiment LOG entry named in the `log` column, where it was read from the `vastai` tool at the time (instance listing and `vastai show user` credit); none is estimated.

- `usd_per_hour`: `dph_total` (GPU plus disk) of the rented offer.
- `cost_usd_by_rate`: hours times `usd_per_hour`. `cost_usd_by_credit`: the drop in account credit across the rental, which also holds download charges; it is the number to count against the budget.
- `estimate_given`: what the quote said before the rental, beside the actual.
- The credit rose between 2026-11-23 (145.47 USD) and 2026-11-29 (245.28 USD) from a top-up; rows before and after are not one running balance. Between rentals the credit also falls a little with no instance running (for example 241.462 to 241.329 USD between bringup-v2 and listen-v1), most likely late charges; those gaps are in no row.

Kept by the experiment agent: add a row at every destroy, in the same commit as the LOG entry when possible.
