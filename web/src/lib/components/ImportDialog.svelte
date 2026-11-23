<script lang="ts">
	// Import a CSV file as a dataset (kept in this browser only): a preview of its first rows with
	// a status per column, the target and the excluded columns, the title, sizes and sampling
	// options. The same rules as the repo's csv specs (#lib/datasets/csv.ts, spec.ts); errors show
	// live, and Import is enabled once the dataset can be drawn. Opened by "Import CSV", a file
	// dropped on the page, or "Edit" on an imported dataset. The task is the edited dataset's, else the
	// app's (Task picker): regression targets are numbers, with no classes.
	import { DatasetError, isMissing, parseCsv, readHeader, strip, toNumber } from '#lib/datasets/csv.ts';
	import { defaultOptions, optionsSpec, specOptions } from '#lib/datasets/options.ts';
	import { importedDataset, type CsvSpec } from '#lib/datasets/spec.ts';
	import type { App } from '#lib/state/app.svelte.ts';
	import type { Task } from '#lib/types.ts';
	import { formatTarget } from '#lib/viz/target.ts';
	import SpecOptions from './SpecOptions.svelte';

	let { app }: { app: App } = $props();

	const MAX_BYTES = 10 * 1024 * 1024;
	const PREVIEW_ROWS = 8;

	let dialog: HTMLDialogElement;
	let fileInput: HTMLInputElement;

	// the file
	let fileName = $state('');
	let text = $state('');
	let fileError = $state('');
	let id = $state('');
	let created = $state(0);
	// the spec, as edited ('' = the default)
	let title = $state('');
	let target = $state('');
	let excluded = $state<string[]>([]);
	let options = $state(defaultOptions());
	let saving = $state(false);
	let task = $state<Task>('classification');
	const regression = $derived(task === 'regression');

	$effect(() => {
		const request = app.importing;
		if (request && !dialog.open) {
			reset();
			task = request.edit?.spec.task ?? app.task;
			if (request.edit) {
				const { spec } = request.edit;
				id = request.edit.id;
				created = request.edit.created;
				fileName = request.edit.fileName;
				text = request.edit.text;
				title = spec.title;
				target = spec.target ?? '';
				excluded = [...(spec.exclude ?? [])];
				options = specOptions(spec);
			} else if (request.file) {
				void readFile(request.file);
			}
			dialog.showModal();
		} else if (!request && dialog.open) dialog.close();
	});

	function reset() {
		fileName = text = fileError = id = title = target = '';
		created = 0;
		excluded = [];
		options = defaultOptions();
	}

	async function readFile(file: File) {
		fileError = '';
		if (file.size > MAX_BYTES) {
			fileError = `${file.name} is ${(file.size / 1e6).toFixed(1)} MB; at most 10 MB can be imported.`;
			return;
		}
		const content = await file.text();
		fileName = file.name;
		text = content;
		title = file.name.replace(/\.[^.]*$/, '');
		target = '';
		excluded = [];
	}

	const parsed = $derived.by(() => {
		if (!text) return null;
		try {
			return { records: parseCsv(text), error: '' };
		} catch (e) {
			return { records: [] as string[][], error: e instanceof Error ? e.message : String(e) };
		}
	});
	const header = $derived(parsed ? readHeader(parsed.records) : []);
	const targetName = $derived(target || header[header.length - 1] || '');

	/** per column: numbers, missing cells and text cells (with the first text value) */
	const columns = $derived(
		header.map((name, c) => {
			let numbers = 0;
			let empty = 0;
			let texts = 0;
			let example = '';
			for (const record of parsed!.records.slice(1)) {
				const cell = strip(record[c] ?? '');
				if (isMissing(cell)) empty++;
				else if (toNumber(cell) !== null) numbers++;
				else if (texts++ === 0) example = cell;
			}
			return { name, numbers, empty, texts, example };
		})
	);
	const textColumns = $derived(columns.filter((c) => c.texts > 0 && c.name !== targetName).map((c) => c.name));

	const spec = $derived.by((): CsvSpec => {
		const s: CsvSpec = { source: 'csv', title: title.trim() || fileName || 'Imported', ...optionsSpec(options, task) };
		if (target) s.target = target;
		if (excluded.length) s.exclude = header.filter((h) => excluded.includes(h));
		return s;
	});

	/** the dataset these settings give, or why there is none */
	const result = $derived.by(() => {
		if (!parsed || parsed.error) return { error: parsed?.error ?? '' };
		try {
			const dataset = importedDataset(id || 'preview', spec, text);
			const limits = app.manifest?.structure.limits;
			if (limits && dataset.feature_names.length > limits.max_features) {
				return { error: `${dataset.feature_names.length} features: the model accepts at most ${limits.max_features}.` };
			}
			if (limits?.max_classes !== undefined && dataset.class_names.length > limits.max_classes) {
				return { error: `${dataset.class_names.length} classes: the model accepts at most ${limits.max_classes}.` };
			}
			return { dataset, error: '' };
		} catch (e) {
			if (e instanceof DatasetError) return { error: e.message };
			throw e;
		}
	});

	function toggle(name: string) {
		excluded = excluded.includes(name) ? excluded.filter((c) => c !== name) : [...excluded, name];
	}

	async function save() {
		if (!result.dataset) return;
		saving = true;
		try {
			await app.saveStored({ kind: 'imported', id: id || crypto.randomUUID(), fileName, text, spec, created: created || Date.now() });
		} catch (e) {
			fileError = `Could not store the dataset in this browser: ${e instanceof Error ? e.message : e}`;
		} finally {
			saving = false;
		}
	}

	function drop(e: DragEvent) {
		e.preventDefault();
		const file = e.dataTransfer?.files[0];
		if (file) void readFile(file);
	}

</script>

<dialog bind:this={dialog} onclose={() => (app.importing = null)} aria-labelledby="import-title" data-testid="import-dialog">
	<header>
		<h2 id="import-title">{id ? 'Edit imported dataset' : 'Import CSV'}{regression ? ' · regression' : ''}</h2>
		<button class="close" aria-label="Close" onclick={() => dialog.close()}>✕</button>
	</header>
	<p class="note">
		{#if regression}
			Numeric columns only, the target too: a column with text must be excluded. Missing values: empty, NA, N/A, NaN,
			null, ?, -; rows without a target are dropped. The file stays in this browser.
		{:else}
			Numeric columns only: a column with text must be the target or excluded. Missing values: empty, NA, N/A, NaN, null,
			?, -. The file stays in this browser.
		{/if}
	</p>

	<div class="file" role="region" aria-label="CSV file" ondragover={(e) => e.preventDefault()} ondrop={drop}>
		<input bind:this={fileInput} type="file" accept=".csv,text/csv" aria-label="CSV file"
			onchange={(e) => e.currentTarget.files?.[0] && readFile(e.currentTarget.files[0])} />
		<button onclick={() => fileInput.click()}>{text ? 'Choose another file' : 'Choose a file'}</button>
		<span class="muted">{fileName || 'or drop a .csv file here'}</span>
	</div>
	{#if fileError}<p class="error" role="alert">{fileError}</p>{/if}

	{#if parsed && !parsed.error && header.length}
		<div class="preview">
			<table data-testid="import-preview">
				<thead>
					<tr>
						{#each columns as col}
							{@const isTarget = col.name === targetName}
							<th class:target={isTarget} class:excluded={excluded.includes(col.name)}>
								<label title={isTarget ? 'the target' : 'use as a feature'}>
									<input type="checkbox" checked={isTarget || !excluded.includes(col.name)} disabled={isTarget}
										onchange={() => toggle(col.name)} aria-label="Use column {col.name}" />
									{col.name}
								</label>
								<div class="status" class:bad={col.texts > 0 && (regression ? isTarget : !isTarget) && !excluded.includes(col.name)}>
									{#if isTarget}{regression && col.texts > 0 ? `target: text ✗ “${col.example}”` : 'target'}{:else if col.texts > 0}text ✗ “{col.example}”{:else}number{/if}{col.empty
										? ` · ${col.empty} missing`
										: ''}
								</div>
							</th>
						{/each}
					</tr>
				</thead>
				<tbody>
					{#each parsed.records.slice(1, 1 + PREVIEW_ROWS) as record}
						<tr>
							{#each columns as col, c}
								<td class:target={col.name === targetName} class:excluded={excluded.includes(col.name)}>{record[c]}</td>
							{/each}
						</tr>
					{/each}
				</tbody>
			</table>
			<div class="muted">{parsed.records.length - 1} rows</div>
		</div>

		<div class="form">
			<label>Title <input bind:value={title} /></label>
			<label>
				Target
				<select value={targetName} onchange={(e) => {
					target = e.currentTarget.value;
					excluded = excluded.filter((c) => c !== target);
				}}>
					{#each header as name}<option value={name}>{name}</option>{/each}
				</select>
			</label>
			{#if textColumns.some((c) => !excluded.includes(c))}
				<button onclick={() => (excluded = [...new Set([...excluded, ...textColumns])])}>Exclude text columns</button>
			{/if}
		</div>
		<SpecOptions bind:options {regression} defaults={{ rows: result.dataset?.samples[0].rows.length, trainSize: result.dataset?.train_size }} />
	{/if}

	{#if result.error}<p class="error" role="alert" data-testid="import-error">{result.error}</p>{/if}
	{#if result.dataset}
		{@const d = result.dataset}
		<p class="muted" data-testid="import-summary">
			{#if regression}
				{@const ys = d.samples[0].labels}
				{d.feature_names.length} features · numeric target ({formatTarget(Math.min(...ys))} to {formatTarget(Math.max(...ys))})
				· {d.samples[0].rows.length} rows, {d.train_size} train
			{:else}
				{d.feature_names.length} features · {d.class_names.length} classes ({d.class_names.join(', ')}) · {d.samples[0].rows.length}
				rows, {d.train_size} train
			{/if}
		</p>
	{/if}
	<footer>
		<button onclick={() => dialog.close()}>Cancel</button>
		<button class="primary" disabled={!result.dataset || saving} onclick={save}>{id ? 'Save' : 'Import'}</button>
	</footer>
</dialog>

<style>
	dialog {
		border: 1px solid var(--border);
		border-radius: 10px;
		background: var(--surface-raised);
		color: var(--text);
		padding: 16px 20px 20px;
		width: min(900px, calc(100vw - 32px));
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
	.file {
		display: flex;
		align-items: center;
		gap: 10px;
		padding: 12px;
		border: 1px dashed var(--border);
		border-radius: 8px;
	}
	.file input[type='file'] {
		display: none;
	}
	.preview {
		margin-top: 12px;
		overflow-x: auto;
	}
	table {
		border-collapse: collapse;
		font: 12px var(--mono);
	}
	th,
	td {
		padding: 3px 8px;
		border-bottom: 1px solid var(--border);
		text-align: left;
		white-space: nowrap;
	}
	th label {
		display: flex;
		gap: 4px;
		align-items: center;
		font-weight: 600;
	}
	.status {
		font-weight: normal;
		color: var(--muted);
	}
	.status.bad {
		color: var(--danger);
	}
	.target {
		background: var(--test-bg);
	}
	.excluded {
		opacity: 0.45;
	}
	.form {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 10px 18px;
		margin-top: 12px;
	}
	.form label {
		display: flex;
		align-items: center;
		gap: 6px;
	}
	.error {
		color: var(--danger);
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
