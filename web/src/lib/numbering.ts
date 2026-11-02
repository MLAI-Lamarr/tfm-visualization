/**
 * Layers, heads, rows and dimensions are counted from 1 on screen. Indices stay 0-based
 * everywhere else (state, tensors, ONNX output names such as layer_0_attn_q); `nr` converts only
 * for display.
 */
export const nr = (index: number) => index + 1;
