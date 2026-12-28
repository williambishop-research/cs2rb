## Appendix A. Partition boundaries

The matches of each map are split in time order, so that every map has its own boundaries. Where two partitions share a date, the split falls between two matches of that day.

The game update of 8 July 2026 that changed the map pool [@valve2026pool] also changed the range and extent of the damage from the bomb's explosion. On the six maps other than Overpass it falls in the validation period, after all training matches and before all test matches, and the whole holdout was played after it. Every Overpass match was played before it. Its effect on either kind of model was not examined.

**Table A1. Date range of each partition (UTC), by map.**

{{t:partitions}}
