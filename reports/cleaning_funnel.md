# Cleaning funnel

| Step | Rows remaining |
|---|---|
| Residential-class sales downloaded (2014-2026) | 714,659 |
| valid sale date and finite price | 714,659 |
| valid parcel identifier (14 digits, including leading zeros) | 714,659 |
| drop exact duplicate deed rows (same doc_no + PIN) | 714,652 |
| price >= $10,000 | 608,994 |
| drop assessor-flagged nominal transfers | 608,277 |
| drop quit-claim / executor / other non-warranty deeds (assessor deed-type filter) | 594,714 |
| single-parcel sales only (multi-parcel price not attributable) | 549,733 |
| drop same PIN re-sold at same price within 365 days (duplicate recording) | 548,844 |
| one sale per PIN per date | 548,844 |
| drop land-only sales (no dwelling transferred) | 547,810 |
| after joins (rows unchanged; left joins) | 547,810 |
| drop sales with no assessor building record at all (likely vacant land / reclassified) | 547,810 |

Rows dropped for missing building record: 0

Sales outside the training-year 0.1% and 99.9% price quantiles **flagged but kept**: low 439, high 734
