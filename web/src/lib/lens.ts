/**
 * The logit lens column's geometry (LogitLensColumn): one CELL px wide column per decoder (L1 … Ln, then Out),
 * GAP px apart, the final decoder FINAL_GAP px further right. The guided tour reveals it one layer at a time.
 */
export const LENS_CELL = 5;
export const LENS_GAP = 1;
export const LENS_FINAL_GAP = 4;

/** x of decoder i of n (the last one is the final decoder) */
export const lensX = (i: number, n: number) => i * (LENS_CELL + LENS_GAP) + (i === n - 1 ? LENS_FINAL_GAP : 0);

/** width of the column with n decoders */
export const lensWidth = (n: number) => lensX(n - 1, n) + LENS_CELL;

/** the share of the column's width up to and including decoder i of n */
export const lensShare = (i: number, n: number) => (i < 0 ? 0 : Math.min(1, (lensX(i, n) + LENS_CELL) / lensWidth(n)));
