<script lang="ts">
	// The formula creator: a synthetic dataset spec (as in datasets/*.json) edited in a form and
	// kept in this browser only. Start from a published synthetic dataset or an empty form; one
	// row per feature (a name and a distribution picked from a dropdown, or a formula that may use
	// earlier features; #lib/datasets/distributions.ts), the label
	// expression (its value is the class index; the classes are detected by drawing points, their
	// names editable), the title and the sampling options. Each field shows its own error; the
	// preview draws the dataset as a scatter plot. Opened by "New dataset" or "Edit" on a created
	// dataset.
	import { loadDataset } from '#lib/data.ts';
	import { DatasetError } from '#lib/datasets/csv.ts';
	import { Expression, ExprError, validName } from '#lib/datasets/expr.ts';
	import {
		DISTRIBUTIONS,
		distributionError,
		distributionValue,
		isDistribution,
		readDistribution,
		type FeatureKind
	} from '#lib/datasets/distributions.ts';
	import { defaultOptions, optionsSpec, specOptions } from '#lib/datasets/options.ts';
	import {
		createdDataset,
		detectClasses,
		SYNTHETIC_ROWS,
		SYNTHETIC_TRAIN,
		type SyntheticSpec
	} from '#lib/datasets/spec.ts';
	import type { App } from '#lib/state/app.svelte.ts';
	import ScatterPreview from './ScatterPreview.svelte';
	import SpecOptions from './SpecOptions.svelte';

	let { app }: { app: App } = $props();

	const EMPTY = '';
	const DEFAULT_TEMPLATE = 'linear';

	let dialog: HTMLDialogElement;
	let id = $state('');
	let created = $state(0);
	let template = $state(EMPTY);
	let title = $state('');
	let nextKey = 0;
	/** a feature as edited: a distribution (kind, a, b; null = an empty field) or a formula (value) */
	interface FeatureRow {
		key: number;
		name: string;
		kind: FeatureKind;
		a: number | null;
		b: number | null;
		value: string;
	}
	let features = $state<FeatureRow[]>([]);
	let label = $state('');
	/** class names typed in this dialog (undefined = not typed) */
	let classNames = $state<(string | undefined)[]>([]);
	/** the loaded spec's class names, and the label they belong to: a changed label drops them */
	let specClasses = $state<string[]>([]);
	let specLabel = $state('');
	let options = $state(defaultOptions());
	let x = $state(0);
	let y = $state(1);
	let saveError = $state('');
	let saving = $state(false);

	const templates = $derived(app.datasets.filter((d) => d.group === 'synthetic'));

	$effect(() => {
		const request = app.creating;
		if (request && !dialog.open) {
			saveError = '';
			x = 0;
			y = 1;
			if (request.edit) {
				id = request.edit.id;
				created = request.edit.created;
				template = EMPTY;
				fill(request.edit.spec);
			} else {
				id = '';
				created = 0;
				const start = templates.find((t) => t.name === DEFAULT_TEMPLATE) ?? templates[0];
				void pick(start?.name ?? EMPTY);
			}
			dialog.showModal();
		} else if (!request && dialog.open) dialog.close();
	});

	function fill(spec: SyntheticSpec) {
		title = spec.title;
		features = spec.features.map((f) => row(f.name, f.value));
		label = spec.label;
		specLabel = spec.label;
		specClasses = [...spec.classes];
		classNames = [];
		options = specOptions(spec);
	}

	function row(name: string, value: string): FeatureRow {
		const d = readDistribution(value);
		return d ? { key: nextKey++, name, ...d, value } : { key: nextKey++, name, kind: 'formula', a: null, b: null, value };
	}

	/** a feature's expression: its distribution's, or the formula as written */
	const featureValue = (f: FeatureRow) =>
		isDistribution(f.kind) && f.a != null && f.b != null ? distributionValue({ kind: f.kind, a: f.a, b: f.b }) : f.value;

	/**
	 * Switch a feature's kind. A formula starts as the distribution's expression; a distribution
	 * takes the formula's parameters if it is one, keeps from / to between uniform and integer
	 * (rounded), else starts from its defaults.
	 */
	function setKind(f: FeatureRow, kind: FeatureKind) {
		if (kind === 'formula') f.value = featureValue(f);
		else {
			const d = readDistribution(featureValue(f));
			const range = (k: FeatureKind) => k === 'uniform' || k === 'integer';
			let [a, b] = DISTRIBUTIONS[kind].defaults;
			if (d?.kind === kind) [a, b] = [d.a, d.b];
			else if (d && range(d.kind) && range(kind)) [a, b] = kind === 'integer' ? [Math.ceil(d.a), Math.floor(d.b)] : [d.a, d.b];
			if (a > b) [a, b] = DISTRIBUTIONS[kind].defaults;
			f.a = a;
			f.b = b;
		}
		f.kind = kind;
	}

	/** Fill the form from a template: a published synthetic dataset, or an empty form */
	async function pick(name: string) {
		template = name;
		if (name === EMPTY) {
			fill({
				source: 'synthetic',
				title: 'My dataset',
				features: [
					{ name: 'x1', value: 'uniform(-1, 1)' },
					{ name: 'x2', value: 'uniform(-1, 1)' }
				],
				label: '',
				classes: []
			});
			return;
		}
		try {
			const published = await loadDataset(name);
			const spec = published.spec as unknown as SyntheticSpec;
			fill({ ...spec, title: `${spec.title} (copy)` });
		} catch (e) {
			saveError = `Could not load the template: ${e instanceof Error ? e.message : e}`;
		}
	}

	/** every feature parsed in order: its expression, or the error for its row */
	const parsed = $derived.by(() => {
		const names: string[] = [];
		return features.map((f, i) => {
			let error = '';
			let expression: Expression | null = null;
			if (!validName(f.name)) error = `'${f.name}' is not a valid name: letters, digits and _, not starting with a digit, no function name`;
			else if (names.includes(f.name)) error = `the name ${f.name} repeats`;
			else if (isDistribution(f.kind)) error = distributionError(f.kind, f.a, f.b);
			if (!error) {
				try {
					expression = new Expression(featureValue(f), names);
				} catch (e) {
					if (!(e instanceof ExprError)) throw e;
					error = e.message;
				}
			}
			if (!error) names.push(f.name);
			return { key: f.key, name: f.name, expression, error, index: i };
		});
	});
	const featuresOk = $derived(parsed.every((p) => p.expression));
	const names = $derived(parsed.flatMap((p) => (p.expression ? [p.name] : [])));

	/** the label without a leading "y =" (the form writes it already) */
	const labelValue = $derived(label.replace(/^\s*y\s*=(?!=)/, ''));
	const labelParsed = $derived.by(() => {
		if (!labelValue.trim()) return { expression: null, error: 'write the label: its value is the class index (true = 1, false = 0)' };
		try {
			return { expression: new Expression(labelValue, names), error: '' };
		} catch (e) {
			if (!(e instanceof ExprError)) throw e;
			return { expression: null, error: e.message };
		}
	});

	/** the number of classes the label gives, or why there is none */
	const detected = $derived.by(() => {
		const expression = labelParsed.expression;
		if (!featuresOk || !expression) return { k: 0, error: '' };
		try {
			return { k: detectClasses(parsed.map((p) => [p.name, p.expression!] as [string, Expression]), expression), error: '' };
		} catch (e) {
			if (e instanceof DatasetError || e instanceof ExprError) return { k: 0, error: e.message };
			throw e;
		}
	});
	const defaultClassName = (c: number) =>
		labelParsed.expression?.boolean && detected.k === 2 ? ['false', 'true'][c] : String(c);
	/** a class's name as shown in its field: typed, else the loaded spec's while its label is unchanged */
	const className = (c: number) => classNames[c] ?? (labelValue.trim() === specLabel.trim() ? (specClasses[c] ?? '') : '');
	const classes = $derived(Array.from({ length: detected.k }, (_, c) => className(c).trim() || defaultClassName(c)));

	const spec = $derived<SyntheticSpec>({
		source: 'synthetic',
		title: title.trim() || 'My dataset',
		features: features.map((f) => ({ name: f.name, value: featureValue(f) })),
		label: labelValue.trim(),
		classes,
		...optionsSpec(options)
	});

	/** the dataset these settings give, or why there is none */
	const result = $derived.by(() => {
		if (!featuresOk || !labelParsed.expression || detected.error || detected.k === 0) return { error: '' };
		try {
			const dataset = createdDataset(id || 'preview', spec);
			const limits = app.manifest?.structure.limits;
			if (limits && dataset.feature_names.length > limits.max_features) {
				return { error: `${dataset.feature_names.length} features: the model accepts at most ${limits.max_features}.` };
			}
			return { dataset, error: '' };
		} catch (e) {
			if (e instanceof DatasetError || e instanceof ExprError) return { error: e.message };
			throw e;
		}
	});

	function addFeature() {
		let n = features.length + 1;
		while (features.some((f) => f.name === `x${n}`)) n++;
		features.push(row(`x${n}`, 'uniform(-1, 1)'));
	}

	function move(i: number, by: number) {
		const j = i + by;
		[features[i], features[j]] = [features[j], features[i]];
	}

	function setClassName(c: number, value: string) {
		const next = [...classNames];
		next[c] = value;
		classNames = next;
	}

	const featureCount = $derived(result.dataset?.feature_names.length ?? 0);
	$effect(() => {
		if (featureCount && x >= featureCount) x = 0;
		if (featureCount && y >= featureCount) y = Math.min(1, featureCount - 1);
	});

	async function save() {
		if (!result.dataset) return;
		saving = true;
		try {
			await app.saveStored({ kind: 'created', id: id || crypto.randomUUID(), spec, created: created || Date.now() });
		} catch (e) {
			saveError = `Could not store the dataset in this browser: ${e instanceof Error ? e.message : e}`;
		} finally {
			saving = false;
		}
	}

	const REFERENCE: [string, string][] = [
		['+ − * / ^', 'arithmetic; ^ is power: x1^2'],
		['< <= > >= == !=', 'comparisons give 1 (true) or 0 (false): x1 > 0'],
		['and or xor not', 'logic: (x1 > 0) xor (x2 > 0)'],
		['abs sqrt exp log', 'abs(x1), sqrt(x1^2 + x2^2)'],
		['sin cos tan', 'sin(pi * x1)'],
		['floor ceil min max', 'floor(x1 * 3), max(x1, x2)'],
		['bin(v, edges…)', 'the bin index: bin(x1, -0.5, 0.5) is 0, 1 or 2'],
		['uniform(a, b)', 'a random decimal number between a and b (continuous)'],
		['normal(mean, sd)', 'a normal random number: x1 + normal(0, 0.1)'],
		['integer(a, b)', 'a random integer from a to b'],
		['pi e true false', 'constants']
	];
</script>

<dialog bind:this={dialog} onclose={() => (app.creating = null)} aria-labelledby="formula-title" data-testid="formula-dialog">
	<header>
		<h2 id="formula-title">{id ? 'Edit dataset' : 'New dataset'}</h2>
		<button class="close" aria-label="Close" onclick={() => dialog.close()}>✕</button>
	</header>
	<p class="note">
		A synthetic dataset from formulas: each feature is drawn by its expression, the label expression gives the class
		index. It stays in this browser.
	</p>

	<div class="columns">
		<div class="edit">
			<div class="form">
				{#if !id}
					<label>
						Start from
						<select value={template} onchange={(e) => pick(e.currentTarget.value)}>
							{#each templates as t}<option value={t.name}>{t.title}</option>{/each}
							<option value={EMPTY}>Empty</option>
						</select>
					</label>
				{/if}
				<label>Title <input bind:value={title} /></label>
			</div>

			<h3>Features</h3>
			<ol class="features">
				{#each features as f, i (f.key)}
					{@const p = parsed[i]}
					<li>
						<div class="row">
							<input class="name" class:invalid={p?.error && !validName(f.name)} bind:value={f.name}
								aria-label="Feature {i + 1} name" />
							<span>=</span>
							<select value={f.kind} onchange={(e) => setKind(f, e.currentTarget.value as FeatureKind)}
								aria-label="Feature {i + 1} distribution">
								{#each Object.entries(DISTRIBUTIONS) as [kind, d]}<option value={kind}>{d.label}</option>{/each}
								<option value="formula">Formula</option>
							</select>
							{#if isDistribution(f.kind)}
								{@const [pa, pb] = DISTRIBUTIONS[f.kind].params}
								<label class="param"><span>{pa}</span>
									<input type="number" step="any" class:invalid={!!p?.error && validName(f.name)} bind:value={f.a}
										aria-label="Feature {i + 1} {pa}" /></label>
								<label class="param"><span>{pb}</span>
									<input type="number" step="any" class:invalid={!!p?.error && validName(f.name)} bind:value={f.b}
										aria-label="Feature {i + 1} {pb}" /></label>
								<span class="spacer"></span>
							{:else}
								<input class="expr" class:invalid={!!p?.error} bind:value={f.value} aria-label="Feature {i + 1} expression"
									spellcheck="false" />
							{/if}
							<button aria-label="Move feature {i + 1} up" disabled={i === 0} onclick={() => move(i, -1)}>↑</button>
							<button aria-label="Move feature {i + 1} down" disabled={i === features.length - 1}
								onclick={() => move(i, 1)}>↓</button>
							<button aria-label="Remove feature {i + 1}" disabled={features.length === 1}
								onclick={() => features.splice(i, 1)}>✕</button>
						</div>
						{#if p?.error}<div class="error" data-testid="feature-error">{p.error}</div>{/if}
					</li>
				{/each}
			</ol>
			<button onclick={addFeature}>Add feature</button>

			<h3>Label</h3>
			<div class="row">
				<span>y =</span>
				<input class="expr" class:invalid={!!(labelParsed.error || detected.error) && !!label.trim()} bind:value={label}
					aria-label="Label" spellcheck="false" />
			</div>
			{#if labelParsed.error || detected.error}
				<div class="error" data-testid="label-error">{labelParsed.error || detected.error}</div>
			{/if}
			{#if detected.k}
				<div class="classes">
					{#each classes as _, c}
						<label>
							<span class="muted">{c}</span>
							<input value={className(c)} placeholder={defaultClassName(c)} aria-label="Class {c} name"
								oninput={(e) => setClassName(c, e.currentTarget.value)} />
						</label>
					{/each}
				</div>
			{/if}

			<details class="reference">
				<summary>Functions</summary>
				<table>
					<tbody>
						{#each REFERENCE as [what, example]}<tr><td><code>{what}</code></td><td>{example}</td></tr>{/each}
					</tbody>
				</table>
				<p class="muted">
					For a feature, pick a distribution or "Formula". A formula may use the features above it and the random
					functions; random draws happen anew for every row. Two uniform features are almost never exactly equal: compare
					integer features with ==.
				</p>
			</details>

			<SpecOptions bind:options defaults={{ rows: SYNTHETIC_ROWS, trainSize: SYNTHETIC_TRAIN }} />
		</div>

		<div class="preview">
			{#if result.dataset}
				{@const fnames = result.dataset.feature_names}
				{#if fnames.length > 2}
					<div class="axes">
						<label>x <select bind:value={x}>{#each fnames as n, c}<option value={c}>{n}</option>{/each}</select></label>
						<label>y <select bind:value={y}>{#each fnames as n, c}<option value={c}>{n}</option>{/each}</select></label>
					</div>
				{/if}
				<ScatterPreview dataset={result.dataset} x={Math.min(x, fnames.length - 1)} y={Math.min(y, fnames.length - 1)} />
			{:else}
				<div class="empty muted">The preview appears once every formula is valid.</div>
			{/if}
		</div>
	</div>

	{#if result.error}<p class="error" role="alert" data-testid="formula-error">{result.error}</p>{/if}
	{#if saveError}<p class="error" role="alert">{saveError}</p>{/if}
	<footer>
		<button onclick={() => dialog.close()}>Cancel</button>
		<button class="primary" disabled={!result.dataset || saving} onclick={save}>{id ? 'Save' : 'Create'}</button>
	</footer>
</dialog>

<style>
	dialog {
		border: 1px solid var(--border);
		border-radius: 10px;
		background: var(--surface-raised);
		color: var(--text);
		padding: 16px 20px 20px;
		width: min(980px, calc(100vw - 32px));
		max-height: calc(100vh - 32px);
	}
	dialog::backdrop {
		background: rgb(0 0 0 / 0.4);
	}
	header {
		display: flex;
		align-items: flex-start;
	}
	h2 {
		flex: 1;
		margin: 0;
		font-size: 16px;
	}
	h3 {
		margin: 14px 0 6px;
		font-size: 13px;
	}
	.close {
		border: none;
		background: none;
		color: var(--muted);
		font-size: 16px;
		cursor: pointer;
	}
	.note,
	.muted {
		color: var(--muted);
	}
	.columns {
		display: flex;
		flex-wrap: wrap;
		gap: 24px;
	}
	.edit {
		flex: 1 1 440px;
		min-width: 0;
	}
	.preview {
		flex: 0 0 380px;
	}
	.form,
	.axes,
	.classes {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 8px 16px;
	}
	.classes {
		margin-top: 8px;
	}
	label {
		display: flex;
		align-items: center;
		gap: 6px;
	}
	.features {
		margin: 0 0 8px;
		padding: 0;
		list-style: none;
	}
	.features li {
		margin-bottom: 6px;
	}
	.row {
		display: flex;
		align-items: center;
		gap: 6px;
	}
	input.name {
		width: 5em;
		font-family: var(--mono);
	}
	.param input {
		width: 5em;
	}
	.param span {
		width: 2.4em;
		text-align: right;
	}
	.spacer {
		flex: 1;
	}
	input.expr {
		flex: 1;
		min-width: 12em;
		font-family: var(--mono);
	}
	.classes input {
		width: 8em;
	}
	.invalid {
		border-color: var(--danger);
		outline-color: var(--danger);
	}
	.error {
		color: var(--danger);
		font-size: 12px;
		margin-top: 2px;
	}
	p.error {
		font-size: inherit;
	}
	.reference {
		margin-top: 12px;
	}
	.reference table {
		border-collapse: collapse;
		font-size: 12px;
		margin-top: 6px;
	}
	.reference td {
		padding: 2px 10px 2px 0;
		vertical-align: top;
	}
	.empty {
		display: flex;
		align-items: center;
		justify-content: center;
		height: 260px;
		border: 1px dashed var(--border);
		border-radius: 8px;
		text-align: center;
		padding: 16px;
	}
	footer {
		display: flex;
		justify-content: flex-end;
		gap: 8px;
		margin-top: 12px;
	}
	.primary {
		font-weight: 600;
	}
</style>
