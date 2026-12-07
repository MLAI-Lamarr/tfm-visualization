/**
 * The guided tour's own texts: the setup, the input and the wrap-up are the same for every model. What a section
 * does comes from the model's structure spec (section.explanation, section.references: tfm_viz/explanations.py).
 */
import type { Task } from '#lib/types.ts';

export const TASK_TEXT: Record<Task, string> = {
	classification: 'predicts one of a few classes per row, e.g. the species of a flower.',
	regression: 'predicts a number per row, e.g. how a disease progresses.'
};

export const SETUP = {
	task: {
		title: 'Pick a task',
		text: 'A tabular foundation model learns from a table it has never seen, in one forward pass. Choose what it should predict; each task has its own models and datasets.'
	},
	model: {
		title: 'Pick a model',
		text: 'Every model here was pretrained on millions of synthetic tables. They differ in how they turn a row into vectors before the in-context layers.'
	},
	dataset: {
		title: 'Pick a dataset',
		text: 'Real datasets come from the literature; synthetic ones are drawn from a formula you can read. Resample draws another sample of the same dataset.'
	},
	input: {
		title: 'The input: one table',
		text: 'Rows above the line are train rows: their features and their label y. Rows below are test rows: the model sees only their features and predicts ŷ. Nothing is trained: the train rows are read in context, in the same forward pass. The tour follows the highlighted test row.'
	},
	wrapup: {
		title: 'The prediction',
		text: 'The ŷ column of the input table now holds every test row’s prediction. Open Plot to see the predictions over two features, click any strip to see how one row was computed, or a column’s title to enlarge it.'
	}
} as const;

/** shown on the card while the forward pass can't start yet */
export const WAITING = {
	loading: 'Loading the model…',
	running: 'Running the model…',
	error: 'The model could not run.'
};

export const SOURCE_LABEL = { paper: 'Paper', blog: 'Blog', code: 'Code' } as const;
