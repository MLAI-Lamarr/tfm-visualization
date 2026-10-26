import type { Stage, TensorData } from '#lib/types.ts';

/** Every renderer gets the stage's output tensor plus the context it is shown in. */
export interface RendererProps {
	tensor: TensorData;
	stage: Stage;
	trainSize: number;
	classNames: string[];
}
