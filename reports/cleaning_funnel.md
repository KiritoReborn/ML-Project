# Cleaning funnel

| Step | Rows remaining |
|---|---|
| Residential-class sales downloaded (2014-2026) | 714,659 |
| valid sale date and price | 714,659 |
| drop exact duplicate deed rows (same doc_no + PIN) | 714,652 |
| price >= $10,000 (non-market / nominal transfers) | 608,994 |
| drop quit-claim / executor / other non-warranty deeds (assessor deed-type filter) | 595,230 |
| single-parcel sales only (multi-parcel price not attributable) | 550,203 |
| drop same PIN re-sold at same price within 365 days (duplicate recording) | 549,312 |
| one sale per PIN per date | 549,312 |
| drop land-only sales (no dwelling transferred) | 548,274 |
| after joins (rows unchanged; left joins) | 548,274 |
| drop sales with no assessor building record at all (likely vacant land / reclassified) | 548,274 |

Rows dropped for missing building record: 0

Extreme-price sales **flagged but kept**: low 549, high 544