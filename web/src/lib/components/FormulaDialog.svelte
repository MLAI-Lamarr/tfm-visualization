<script lang="ts">
	// The formula creator: a synthetic dataset spec (as in datasets/*.json) edited in a form and
	// kept in this browser only. Start from a published synthetic dataset (cards with a thumbnail of
	// its first sample) or an empty form; one row per feature (a name and a distribution picked from
	// a dropdown, or a formula that may use earlier features; #lib/datasets/distributions.ts) with a
	// histogram of its values in the preview sample, the label expression (its value is the class
	// index; the classes are detected by drawing points, their names editable), the title and the
	// sampling options. Under the formula field being edited, an insert bar offers the names it may
	// use, operators and functions. Each field shows only its own error (a feature with an error
	// still counts as defined for the fields below it); the preview draws the dataset as a scatter
	// plot and keeps the last valid one, dimmed, while there are errors. Opened by "New dataset" or
	// "Edit" on a created dataset. The task is the edited dataset's, else the app's (Task picker): a
	// regression label is any number (the target), with no classes, and the templates are the task's.
	import { tick, untrack } from 'svelte';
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
	import type { Dataset, Task } from '#lib/types.ts';
	import { classColor } from '#lib/viz/colors.ts';
	import MiniScatter from '#lib/viz/MiniScatter.svelte';
	import { theme } from '#lib/viz/theme.svelte.ts';
	import ScatterPreview from './ScatterPreview.svelte';
	import SpecOptions from './SpecOptions.svelte';

	let { app }: { app: App } = $props();

	const EMPTY = '';
	const DEFAULT_TEMPLATE: Record<Task, string> = { classification: 'linear', regression: 'linear_reg' };
	const LABEL = 'label';

	let dialog: HTMLDialogElement;
	let id = $state('');
	let created = $state(0);
	let template = $state(EMPTY);
	let task = $state<Task>('classification');
	const regression = $derived(task === 'regression');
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
	/** the formula field the insert bar writes into: a feature's key or LABEL */
	let active = $state<number | typeof LABEL>(LABEL);
	/** the formula fields by feature key or LABEL (not state: only read when inserting) */
	const inputs: Record<string, HTMLInputElement | undefined> = {};
	/** the last dataset the form gave, kept for the preview while there are errors */
	let shown = $state.raw<Dataset | null>(null);
	/** the published templates, loaded once for their thumbnails */
	let loaded = $state.raw<Record<string, Dataset>>({});

	const templates = $derived(app.datasets.filter((d) => d.group === 'synthetic' && d.task === task));

	$effect(() => {
		const request = app.creating;
		if (request && !dialog.open) {
			saveError = '';
			shown = null;
			active = LABEL;
			x = 0;
			y = 1;
			task = request.edit?.spec.task ?? app.task;
			if (request.edit) {
				id = request.edit.id;
				created = request.edit.created;
				template = EMPTY;
				fill(request.edit.spec);
			} else {
				id = '';
				created = 0;
				const start = templates.find((t) => t.name === DEFAULT_TEMPLATE[task]) ?? templates[0];
				void pick(start?.name ?? EMPTY);
				for (const t of templates) void load(t.name).catch(() => {});
			}
			dialog.showModal();
		} else if (!request && dialog.open) dialog.close();
	});

	async function load(name: string): Promise<Dataset> {
		const cached = untrack(() => loaded[name]);
		if (cached) return cached;
		const dataset = await loadDataset(name);
		loaded = { ...untrack(() => loaded), [name]: dataset };
		return dataset;
	}

	function fill(spec: SyntheticSpec) {
		title = spec.title;
		features = spec.features.map((f) => row(f.name, f.value));
		label = spec.label;
		specLabel = spec.label;
		specClasses = [...(spec.classes ?? [])];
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
	async function setKind(f: FeatureRow, kind: FeatureKind) {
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
		if (kind === 'formula') {
			active = f.key;
			await tick();
			inputs[f.key]?.focus();
		}
	}

	/** Fill the form from a template: a published synthetic dataset, or an empty form */
	async function pick(name: string) {
		template = name;
		active = LABEL;
		if (name === EMPTY) {
			fill({
				source: 'synthetic',
				title: 'My dataset',
				features: [
					{ name: 'x1', value: 'uniform(-1, 1)' },
					{ name: 'x2', value: 'uniform(-1, 1)' }
				],
				label: ''
			});
			return;
		}
		try {
			const published = await load(name);
			const spec = published.spec as unknown as SyntheticSpec;
			fill({ ...spec, title: `${spec.title} (copy)` });
		} catch (e) {
			saveError = `Could not load the template: ${e instanceof Error ? e.message : e}`;
		}
	}

	/**
	 * Every feature parsed in order: its expression, or the error for its row, and the names it may
	 * use. A feature with a valid, new name counts as defined even when its value has an error, so
	 * the fields below it report only their own errors.
	 */
	const parsed = $derived.by(() => {
		const names: string[] = [];
		return features.map((f, i) => {
			const before = [...names];
			let error = '';
			let nameError = false;
			let expression: Expression | null = null;
			if (!validName(f.name)) {
				error = `'${f.name}' is not a valid name: letters, digits and _, not starting with a digit, no function name`;
				nameError = true;
			} else if (names.includes(f.name)) {
				error = `the name ${f.name} repeats`;
				nameError = true;
			} else if (isDistribution(f.kind)) error = distributionError(f.kind, f.a, f.b);
			if (!error) {
				try {
					expression = new Expression(featureValue(f), before);
				} catch (e) {
					if (!(e instanceof ExprError)) throw e;
					error = e.message;
				}
			}
			if (!nameError) names.push(f.name);
			return { key: f.key, name: f.name, expression, error, nameError, before, index: i };
		});
	});
	const featuresOk = $derived(parsed.every((p) => p.expression));
	/** every defined feature name (also those whose value has an error) */
	const names = $derived(parsed.flatMap((p) => (p.nameError ? [] : [p.name])));

	/** the label without a leading "y =" (the form writes it already) */
	const labelValue = $derived(label.replace(/^\s*y\s*=(?!=)/, ''));
	const labelParsed = $derived.by(() => {
		if (!labelValue.trim()) {
			const what = regression ? 'its value is the target, a number' : 'its value is the class index (true = 1, false = 0)';
			return { expression: null, error: `write the label: ${what}` };
		}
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
		if (!featuresOk || !expression || regression) return { k: 0, error: '' };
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
		...(regression ? {} : { classes }),
		...optionsSpec(options, task)
	});

	/** the dataset these settings give, or why there is none */
	const result = $derived.by(() => {
		if (!featuresOk || !labelParsed.expression || detected.error || (!regression && detected.k === 0)) return { error: '' };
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
	$effect(() => {
		if (result.dataset) shown = result.dataset;
	});
	const stale = $derived(!result.dataset && !!shown);
	const problems = $derived(
		parsed.filter((p) => p.error).length + (labelParsed.error || detected.error ? 1 : 0) + (result.error ? 1 : 0)
	);

	/** a feature's values in the shown sample as 14 bins (heights 0 … 1), or null if not drawn */
	function histogram(name: string): number[] | null {
		const at = shown?.feature_names.indexOf(name) ?? -1;
		if (!shown || at < 0) return null;
		const values = shown.samples[0].rows.map((r) => r[at]).filter(Number.isFinite);
		if (!values.length) return null;
		const lo = Math.min(...values);
		const hi = Math.max(...values);
		const n = 14;
		const bins = new Array(n).fill(0);
		for (const v of values) bins[hi > lo ? Math.min(n - 1, Math.floor(((v - lo) / (hi - lo)) * n)) : Math.floor(n / 2)]++;
		const top = Math.max(...bins);
		return bins.map((b) => b / top);
	}

	function addFeature() {
		let n = features.length + 1;
		while (features.some((f) => f.name === `x${n}`)) n++;
		features.push(row(`x${n}`, 'uniform(-1, 1)'));
	}

	function move(i: number, by: number) {
		const j = i + by;
		[features[i], features[j]] = [features[j], features[i]];
	}

	function remove(i: number) {
		if (active === features[i].key) active = LABEL;
		features.splice(i, 1);
	}

	function setClassName(c: number, value: string) {
		const next = [...classNames];
		next[c] = value;
		classNames = next;
	}

	const featureCount = $derived(shown?.feature_names.length ?? 0);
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

	/** an insert bar chip: its text, how far the caret goes back after it (into the parentheses) */
	interface Chip {
		label: string;
		text: string;
		back?: number;
		help: string;
	}
	const OPERATORS: Chip[] = [
		{ label: '+', text: ' + ', help: 'add' },
		{ label: '−', text: ' - ', help: 'subtract' },
		{ label: '*', text: ' * ', help: 'multiply' },
		{ label: '/', text: ' / ', help: 'divide' },
		{ label: '>', text: ' > ', help: 'greater than: 1 (true) or 0 (false)' },
		{ label: '<', text: ' < ', help: 'less than: 1 (true) or 0 (false)' },
		{ label: '==', text: ' == ', help: 'equal: compare integer features' },
		{ label: 'and', text: ' and ', help: 'both are true' },
		{ label: 'or', text: ' or ', help: 'at least one is true' },
		{ label: 'xor', text: ' xor ', help: 'exactly one is true' },
		{ label: 'not', text: 'not ', help: 'the opposite' },
		{ label: '^', text: '^', help: 'power: x1^2' }
	];
	const FUNCTIONS: Chip[] = [
		{ label: 'abs', text: 'abs()', back: 1, help: 'absolute value' },
		{ label: 'sqrt', text: 'sqrt()', back: 1, help: 'square root' },
		{ label: 'sin', text: 'sin()', back: 1, help: 'sine: sin(pi * x1)' },
		{ label: 'cos', text: 'cos()', back: 1, help: 'cosine' },
		{ label: 'exp', text: 'exp()', back: 1, help: 'e to the power' },
		{ label: 'log', text: 'log()', back: 1, help: 'natural logarithm' },
		{ label: 'min', text: 'min(, )', back: 3, help: 'the smaller of two values' },
		{ label: 'max', text: 'max(, )', back: 3, help: 'the larger of two values' },
		{ label: 'floor', text: 'floor()', back: 1, help: 'round down' },
		{ label: 'bin', text: 'bin(, -0.5, 0.5)', back: 12, help: 'the bin index: bin(x1, -0.5, 0.5) is 0, 1 or 2' },
		{ label: 'pi', text: 'pi', help: '3.14159…' }
	];
	const RANDOM: Chip[] = [
		{ label: '+ noise', text: ' + normal(0, 0.1)', help: 'add normal noise with sd 0.1' },
		{ label: 'normal', text: 'normal(0, 1)', help: 'a normal random number (mean, sd), drawn anew per row' },
		{ label: 'uniform', text: 'uniform(-1, 1)', help: 'a random decimal number between a and b' },
		{ label: 'integer', text: 'integer(1, 3)', help: 'a random whole number from a to b' }
	];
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

	/** Insert a chip's text at the caret of the active formula field, keeping the focus there */
	async function insert(chip: Chip) {
		const el = inputs[active];
		if (!el) return;
		const current = el.value;
		const start = el.selectionStart ?? current.length;
		const end = el.selectionEnd ?? start;
		const before = current.slice(0, start);
		let text = chip.text;
		if (/[\w)]$/.test(before) && /^[\w(]/.test(text)) text = ` ${text}`;
		if (/\s$/.test(before) && text.startsWith(' ')) text = text.slice(1);
		const next = before + text + current.slice(end);
		if (active === LABEL) label = next;
		else {
			const f = features.find((g) => g.key === active);
			if (f) f.value = next;
		}
		await tick();
		const caret = before.length + text.length - (chip.back ?? 0);
		el.focus();
		el.setSelectionRange(caret, caret);
	}
</script>

{#snippet insertBar(available: string[], hint: string)}
	<div class="insert" data-testid="insert-bar">
		<span class="hint">{hint}</span>
		<div class="chips">
			{#each available as n}
				<button class="chip name" title="the feature {n}" onmousedown={(e) => e.preventDefault()}
					onclick={() => insert({ label: n, text: n, help: '' })}>{n}</button>
			{/each}
			{#if available.length}<span class="sep"></span>{/if}
			{#each OPERATORS as c}
				<button class="chip op" title={c.help} onmousedown={(e) => e.preventDefault()} onclick={() => insert(c)}>{c.label}</button>
			{/each}
			<span class="sep"></span>
			{#each FUNCTIONS as c}
				<button class="chip fn" title={c.help} onmousedown={(e) => e.preventDefault()} onclick={() => insert(c)}>{c.label}</button>
			{/each}
			<span class="sep"></span>
			{#each RANDOM as c}
				<button class="chip rnd" title={c.help} onmousedown={(e) => e.preventDefault()} onclick={() => insert(c)}>{c.label}</button>
			{/each}
		</div>
	</div>
{/snippet}

<dialog bind:this={dialog} onclose={() => (app.creating = null)} aria-labelledby="formula-title" data-testid="formula-dialog">
	<header>
		<div>
			<h2 id="formula-title">{id ? 'Edit dataset' : 'New dataset'}{regression ? ' · regression' : ''}</h2>
			<p class="note">Describe each feature and the label with a formula. The dataset stays in this browser.</p>
		</div>
		<button class="close" aria-label="Close" onclick={() => dialog.close()}>✕</button>
	</header>

	{#if !id}
		<div class="templates" role="group" aria-label="Start from">
			<span class="step-title">Start from</span>
			<div class="cards">
				{#each templates as t}
					{@const d = loaded[t.name]}
					<button class="card" class:selected={template === t.name} aria-pressed={template === t.name}
						onclick={() => pick(t.name)}>
						<span class="thumb">
							{#if d}<MiniScatter rows={d.samples[0].rows} labels={d.samples[0].labels} {regression} />{/if}
						</span>
						<span class="card-title">{t.title}</span>
					</button>
				{/each}
				<button class="card" class:selected={template === EMPTY} aria-pressed={template === EMPTY} onclick={() => pick(EMPTY)}>
					<span class="thumb blank">+</span>
					<span class="card-title">Empty</span>
				</button>
			</div>
		</div>
	{/if}

	<div class="columns">
		<div class="edit">
			<label class="title-field">
				<span>Title</span>
				<input bind:value={title} placeholder="My dataset" />
			</label>

			<section>
				<h3><span class="badge">1</span> Features <span class="sub">drawn anew for every row, top to bottom</span></h3>
				<ol class="features">
					{#each features as f, i (f.key)}
						{@const p = parsed[i]}
						{@const bars = histogram(f.name)}
						<li class:has-error={!!p?.error}>
							<div class="feature">
								<input class="name" class:invalid={p?.nameError} bind:value={f.name} aria-label="Feature {i + 1} name"
									spellcheck="false" />
								<span class="eq">=</span>
								<select value={f.kind} onchange={(e) => setKind(f, e.currentTarget.value as FeatureKind)}
									aria-label="Feature {i + 1} distribution" title={isDistribution(f.kind) ? DISTRIBUTIONS[f.kind].help : 'any expression'}>
									{#each Object.entries(DISTRIBUTIONS) as [kind, d]}<option value={kind}>{d.label}</option>{/each}
									<option value="formula">Formula</option>
								</select>
								{#if isDistribution(f.kind)}
									{@const [pa, pb] = DISTRIBUTIONS[f.kind].params}
									<div class="params">
										<label class="param"><span>{pa}</span>
											<input type="number" step="any" class:invalid={!!p?.error && !p.nameError} bind:value={f.a}
												aria-label="Feature {i + 1} {pa}" /></label>
										<label class="param"><span>{pb}</span>
											<input type="number" step="any" class:invalid={!!p?.error && !p.nameError} bind:value={f.b}
												aria-label="Feature {i + 1} {pb}" /></label>
									</div>
								{:else}
									<input class="expr" class:invalid={!!p?.error && !p.nameError} bind:value={f.value}
										bind:this={inputs[f.key]} onfocus={() => (active = f.key)} aria-label="Feature {i + 1} expression"
										spellcheck="false" autocomplete="off" />
								{/if}
								<span class="hist" title="its values in the preview sample">
									{#if bars}
										<svg width="56" height="22" aria-hidden="true" class:stale>
											{#each bars as h, b}<rect x={b * 4} y={22 - Math.max(1, h * 20)} width="3" height={Math.max(1, h * 20)} />{/each}
										</svg>
									{/if}
								</span>
								<div class="actions">
									<button class="icon" title="Move up" aria-label="Move feature {i + 1} up" disabled={i === 0}
										onclick={() => move(i, -1)}>↑</button>
									<button class="icon" title="Move down" aria-label="Move feature {i + 1} down"
										disabled={i === features.length - 1} onclick={() => move(i, 1)}>↓</button>
									<button class="icon danger" title="Remove" aria-label="Remove feature {i + 1}"
										disabled={features.length === 1} onclick={() => remove(i)}>✕</button>
								</div>
							</div>
							{#if p?.error}<div class="error" data-testid="feature-error">{p.error}</div>{/if}
							{#if f.kind === 'formula' && active === f.key && p}
								{@render insertBar(p.before, p.before.length ? 'Use the features above, operators, functions and random draws' : 'The first feature can use functions and random draws')}
							{/if}
						</li>
					{/each}
				</ol>
				<button class="add" onclick={addFeature}>+ Add feature</button>
			</section>

			<section>
				<h3>
					<span class="badge">2</span> Label
					<span class="sub">{regression ? 'its value is the target: any number' : 'its value is the class: true = 1, false = 0, or 0, 1, 2 …'}</span>
				</h3>
				<div class="label-field" class:invalid={!!(labelParsed.error || detected.error) && !!label.trim()}>
					<span class="prefix">y =</span>
					<input bind:value={label} bind:this={inputs[LABEL]} onfocus={() => (active = LABEL)} aria-label="Label"
						spellcheck="false" autocomplete="off" placeholder={regression ? '2 * x1 - x2 + normal(0, 0.1)' : 'x1 + x2 > 0'} />
				</div>
				{#if labelParsed.error || detected.error}
					<div class="error" data-testid="label-error">{labelParsed.error || detected.error}</div>
				{/if}
				{#if active === LABEL}{@render insertBar(names, regression ? 'Combine the features into a number' : 'Combine the features into a class')}{/if}
				{#if detected.k}
					<div class="classes">
						<span class="classes-title">Classes</span>
						{#each classes as _, c}
							<label class="class">
								<span class="swatch" style:background={classColor(c, theme.dark)}></span>
								<span class="idx">{c}</span>
								<input value={className(c)} placeholder={defaultClassName(c)} aria-label="Class {c} name"
									oninput={(e) => setClassName(c, e.currentTarget.value)} />
							</label>
						{/each}
					</div>
				{/if}
			</section>

			<section>
				<h3><span class="badge">3</span> Sampling</h3>
				<SpecOptions bind:options {regression} defaults={{ rows: SYNTHETIC_ROWS, trainSize: SYNTHETIC_TRAIN }} />
			</section>

			<details class="reference">
				<summary>All functions</summary>
				<table>
					<tbody>
						{#each REFERENCE as [what, example]}<tr><td><code>{what}</code></td><td>{example}</td></tr>{/each}
					</tbody>
				</table>
				<p class="muted">
					A formula may use the features above it and the random functions; random draws happen anew for every row. Two
					uniform features are almost never exactly equal: compare integer features with ==.
				</p>
			</details>
		</div>

		<aside class="preview">
			<div class="preview-head">
				<span class="step-title">Preview</span>
				{#if shown && shown.feature_names.length > 2}
					{@const fnames = shown.feature_names}
					<div class="axes">
						<label>x <select bind:value={x}>{#each fnames as n, c}<option value={c}>{n}</option>{/each}</select></label>
						<label>y <select bind:value={y}>{#each fnames as n, c}<option value={c}>{n}</option>{/each}</select></label>
					</div>
				{/if}
			</div>
			{#if shown}
				{@const fnames = shown.feature_names}
				<div class="plot" class:stale>
					<ScatterPreview dataset={shown} x={Math.min(x, fnames.length - 1)} y={Math.min(y, fnames.length - 1)} />
				</div>
				{#if stale}<p class="stale-note" data-testid="preview-stale">Showing the last valid version: fix the errors to update it.</p>{/if}
			{:else}
				<div class="empty muted">The preview appears once every formula is valid.</div>
			{/if}
		</aside>
	</div>

	{#if result.error}<p class="error banner" role="alert" data-testid="formula-error">{result.error}</p>{/if}
	{#if saveError}<p class="error banner" role="alert">{saveError}</p>{/if}
	<footer>
		<span class="summary" class:bad={problems > 0} data-testid="formula-summary">
			{#if result.dataset}
				{@const d = result.dataset}
				{`✓ ${d.feature_names.length} features · ${regression ? 'numeric target' : `${d.class_names.length} classes`} · ${d.samples[0].rows.length} rows (${d.train_size} train)`}
			{:else if problems}
				{problems} {problems === 1 ? 'field needs' : 'fields need'} a fix
			{/if}
		</span>
		<button class="secondary" onclick={() => dialog.close()}>Cancel</button>
		<button class="primary" disabled={!result.dataset || saving} onclick={save}>{id ? 'Save' : 'Create'}</button>
	</footer>
</dialog>

<style>
	dialog {
		border: 1px solid var(--border);
		border-radius: 12px;
		background: var(--surface-raised);
		color: var(--text);
		padding: 18px 22px 18px;
		width: min(1060px, calc(100vw - 32px));
		max-height: calc(100vh - 32px);
		box-shadow: 0 18px 48px rgb(0 0 0 / 0.25);
	}
	dialog::backdrop {
		background: rgb(0 0 0 / 0.4);
	}

	/* controls (also inside SpecOptions) */
	dialog :global(input:not([type='checkbox']):not([type='range'])),
	dialog :global(select) {
		font: inherit;
		color: var(--text);
		background: var(--bg);
		border: 1px solid var(--border);
		border-radius: 6px;
		padding: 4px 8px;
		min-height: 28px;
		box-sizing: border-box;
	}
	dialog :global(input:focus-visible),
	dialog :global(select:focus-visible),
	dialog :global(button:focus-visible) {
		outline: 2px solid var(--accent);
		outline-offset: 1px;
	}
	dialog :global(input::placeholder) {
		color: var(--muted);
		opacity: 0.7;
	}
	dialog :global(summary) {
		cursor: pointer;
		color: var(--muted);
	}
	button {
		font: inherit;
		color: var(--text);
		background: var(--surface);
		border: 1px solid var(--border);
		border-radius: 6px;
		padding: 4px 12px;
		cursor: pointer;
	}
	button:hover:not(:disabled) {
		background: var(--hover);
	}
	button:disabled {
		opacity: 0.4;
		cursor: default;
	}

	header {
		display: flex;
		align-items: flex-start;
		gap: 12px;
	}
	header > div {
		flex: 1;
	}
	h2 {
		margin: 0;
		font-size: 18px;
	}
	.close {
		border: none;
		background: none;
		color: var(--muted);
		font-size: 16px;
		padding: 2px 6px;
	}
	.note {
		margin: 2px 0 0;
	}
	.note,
	.muted,
	.sub {
		color: var(--muted);
	}
	.step-title {
		font-size: 11px;
		font-weight: 600;
		letter-spacing: 0.06em;
		text-transform: uppercase;
		color: var(--muted);
	}

	/* templates */
	.templates {
		margin-top: 14px;
	}
	.cards {
		display: flex;
		flex-wrap: wrap;
		gap: 8px;
		margin-top: 6px;
	}
	.card {
		display: flex;
		align-items: center;
		gap: 8px;
		padding: 4px 12px 4px 4px;
		background: var(--bg);
		border-radius: 8px;
		text-align: left;
	}
	.card.selected {
		border-color: var(--accent);
		box-shadow: 0 0 0 1px var(--accent);
		background: var(--band-pin);
	}
	.thumb {
		display: grid;
		place-items: center;
		width: 64px;
		height: 44px;
		border-radius: 5px;
		background: var(--surface);
	}
	.thumb.blank {
		color: var(--muted);
		font-size: 20px;
	}
	.card-title {
		font-size: 13px;
		max-width: 11em;
	}

	/* layout */
	.columns {
		display: flex;
		flex-wrap: wrap;
		gap: 24px;
		margin-top: 16px;
	}
	.edit {
		flex: 1 1 560px;
		min-width: 0;
	}
	.preview {
		flex: 0 0 380px;
		align-self: flex-start;
		position: sticky;
		top: 0;
		background: var(--surface);
		border-radius: 10px;
		padding: 10px 12px 12px;
	}
	.preview-head {
		display: flex;
		align-items: center;
		justify-content: space-between;
		min-height: 28px;
		margin-bottom: 6px;
	}
	.axes {
		display: flex;
		gap: 10px;
	}
	label {
		display: flex;
		align-items: center;
		gap: 6px;
	}
	.title-field span {
		width: 3em;
		color: var(--muted);
	}
	.title-field input {
		flex: 1;
		font-size: 15px;
		font-weight: 600;
	}
	section {
		margin-top: 14px;
		padding-top: 12px;
		border-top: 1px solid var(--border);
	}
	h3 {
		display: flex;
		align-items: baseline;
		gap: 8px;
		margin: 0 0 8px;
		font-size: 14px;
	}
	.sub {
		font-weight: normal;
		font-size: 12px;
	}
	.badge {
		display: inline-grid;
		place-items: center;
		width: 18px;
		height: 18px;
		border-radius: 50%;
		background: var(--accent);
		color: var(--bg);
		font-size: 11px;
		align-self: center;
	}

	/* features */
	.features {
		margin: 0 0 8px;
		padding: 0;
		list-style: none;
	}
	.features li {
		padding: 4px 6px;
		margin: 0 -6px 2px;
		border-radius: 8px;
	}
	.features li:focus-within {
		background: var(--surface);
	}
	.feature {
		display: grid;
		grid-template-columns: 5.5em auto 7.5em minmax(0, 1fr) 56px auto;
		align-items: center;
		gap: 6px;
	}
	.eq {
		color: var(--muted);
	}
	input.name {
		width: 100%;
		font-family: var(--mono);
	}
	.params {
		display: flex;
		gap: 10px;
	}
	.param span {
		color: var(--muted);
		font-size: 12px;
	}
	.param input {
		width: 5.5em;
	}
	input.expr,
	.label-field input {
		width: 100%;
		font-family: var(--mono);
	}
	.hist {
		display: flex;
		align-items: flex-end;
		height: 22px;
	}
	.hist rect {
		fill: var(--accent);
		opacity: 0.75;
	}
	.hist svg.stale rect {
		opacity: 0.3;
	}
	.actions {
		display: flex;
		gap: 2px;
	}
	.icon {
		border: none;
		background: none;
		color: var(--muted);
		padding: 2px 6px;
	}
	.icon.danger:hover:not(:disabled) {
		color: var(--danger);
	}
	.add {
		border-style: dashed;
		background: none;
		color: var(--accent);
	}

	/* label */
	.label-field {
		display: flex;
		align-items: center;
		border: 1px solid var(--border);
		border-radius: 6px;
		background: var(--bg);
	}
	.label-field:focus-within {
		outline: 2px solid var(--accent);
		outline-offset: 1px;
	}
	.label-field .prefix {
		flex: none;
		white-space: nowrap;
		padding: 0 4px 0 10px;
		font-family: var(--mono);
		color: var(--muted);
	}
	.label-field input {
		flex: 1;
		min-width: 0;
		border: none !important;
		outline: none !important;
		background: transparent !important;
		font-size: 15px;
	}
	.classes {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 6px 14px;
		margin-top: 10px;
	}
	.classes-title {
		color: var(--muted);
		font-size: 12px;
	}
	.class .swatch {
		width: 10px;
		height: 10px;
		border-radius: 50%;
	}
	.class .idx {
		color: var(--muted);
		font-family: var(--mono);
		font-size: 12px;
	}
	.class input {
		width: 9em;
	}

	/* insert bar */
	.insert {
		margin-top: 6px;
	}
	.hint {
		font-size: 11px;
		color: var(--muted);
	}
	.chips {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 4px;
		margin-top: 3px;
	}
	.chip {
		font-family: var(--mono);
		font-size: 12px;
		padding: 1px 7px;
		border-radius: 999px;
		background: var(--bg);
	}
	.chip.name {
		color: var(--accent);
		border-color: var(--accent);
		font-weight: 600;
	}
	.chip.rnd {
		color: var(--series-3);
	}
	.sep {
		width: 1px;
		height: 14px;
		background: var(--border);
		margin: 0 3px;
	}

	/* states */
	.invalid,
	.label-field.invalid {
		border-color: var(--danger) !important;
	}
	.error {
		color: var(--danger);
		font-size: 12px;
		margin-top: 3px;
	}
	.error.banner {
		font-size: inherit;
		margin: 12px 0 0;
		padding: 6px 10px;
		border-radius: 6px;
		background: color-mix(in srgb, var(--danger) 10%, transparent);
	}
	.plot.stale {
		opacity: 0.35;
		filter: grayscale(0.6);
	}
	.stale-note {
		margin: 6px 0 0;
		font-size: 12px;
		color: var(--danger);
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

	.reference {
		margin-top: 14px;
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

	footer {
		display: flex;
		align-items: center;
		gap: 8px;
		margin-top: 16px;
		padding-top: 12px;
		border-top: 1px solid var(--border);
	}
	.summary {
		flex: 1;
		color: var(--good);
		font-size: 13px;
	}
	.summary.bad {
		color: var(--danger);
	}
	.primary {
		background: var(--accent);
		border-color: var(--accent);
		color: var(--bg);
		font-weight: 600;
		padding: 5px 18px;
	}
	.primary:hover:not(:disabled) {
		background: var(--accent);
		filter: brightness(1.08);
	}
</style>
