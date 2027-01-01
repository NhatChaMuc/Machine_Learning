// Inference only. 00_core and 06_export define the feature order and parity checks.
async function unpack(encoded) {
  const bytes = Uint8Array.from(atob(encoded), c => c.charCodeAt(0));
  const raw = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Response(raw).text();
}

function parseRanker(text, manifest) {
  const blocks = text.trim().split(/\nTree=\d+\r?\n/);
  const header = blocks.shift();
  const names = header.match(/^feature_names=(.*)$/m)?.[1].trim().split(' ');
  if (names?.join() !== manifest.features.join() || blocks.length !== manifest.trees ||
      !header.includes('objective=lambdarank')) throw Error('Sai cấu trúc LightGBM.');
  const trees = blocks.map(block => {
    const fields = {};
    for (const row of block.split(/\r?\n/)) {
      if (!row) break;
      const [key, raw] = row.split('=');
      if (['split_feature','threshold','left_child','right_child','leaf_value'].includes(key))
        fields[key] = raw.trim().split(' ').map(Number);
    }
    return fields;
  });
  // Numerical splits only. Export rejects categorical splits and zero-as-missing.
  return input => {
    let total = 0;
    for (const tree of trees) {
      let at = 0;
      while (at >= 0) {
        at = input[tree.split_feature[at]] <= tree.threshold[at]
          ? tree.left_child[at] : tree.right_child[at];
      }
      total += tree.leaf_value[~at];
    }
    return total;
  };
}

async function engine(data) {
  const {manifest} = data;
  const [raw, model] = await Promise.all([unpack(data.index), unpack(data.model)]);
  const {items, categories} = JSON.parse(raw);
  if (items.length !== manifest.catalog) throw Error('Chỉ mục sản phẩm chưa đầy đủ.');
  const score = parseRanker(model, manifest);
  const rows = new Map(items.map(row => [row[0], row]));
  const popular = items.map(row => row[0]);
  const attr = id => rows.get(id) || [id, -1, -1, 0, 0, []];
  const width = manifest.width;

  function candidates(history, count) {
    const reverse = history.slice().reverse();
    const seen = new Set(reverse);
    const last = attr(reverse[0])[1];
    const cats = new Set(history.map(i => attr(i)[1]));
    const edges = new Map();
    reverse.forEach((source, pos) => {
      const pairs = attr(source)[5], weight = manifest.decay[pos];
      for (let j = 0; j < pairs.length; j += 2) {
        const id = pairs[j], value = pairs[j+1];
        if (seen.has(id)) continue;
        if (!edges.has(id)) edges.set(id, [0, pos ? 0 : value, weight]);
        edges.get(id)[0] += value * weight;
      }
    });
    fill: for (const pool of [categories[last] || [], popular]) {
      for (const id of pool) {
        if (!seen.has(id) && !edges.has(id)) edges.set(id, [0,0,0]);
        if (edges.size >= 3 * count) break fill;
      }
    }
    const next = [...edges.keys()].sort((a,b) =>
      edges.get(b)[0] - edges.get(a)[0] || attr(b)[4] - attr(a)[4] || attr(b)[3] - attr(a)[3]);
    return [...seen, ...next].slice(0, count).map((id, j) => {
      const [,cat,available,pop,recent] = attr(id);
      const [co, coLast, recency] = edges.get(id) || [0,0,0];
      const features = [
        co, coLast, Math.log1p(pop), Math.log1p(recent), +(cat >= 0 && cat === last),
        +(cat >= 0 && cats.has(cat)), Math.log1p(categories[cat]?.length || 0),
        recency, j+1, history.length, available, +seen.has(id),
        seen.has(id) ? j+1 : 0, history.filter(x => x === id).length
      ];
      return {id, rank:j+1, score:score(features), co, same:!!features[4], repeat:seen.has(id)};
    });
  }

  function recommend(input, k=20, hide=false) {
    const start = performance.now();
    const history = input.slice(-50);
    const seen = new Set(history);
    const enough = Math.max(width, hide ? seen.size + k : 0);
    const batch = candidates(history, enough);
    const visible = batch.filter(x => !hide || !x.repeat);
    const lgb = visible.slice().sort((a,b) => b.score-a.score || a.rank-b.rank).slice(0,k);
    const ms = performance.now() - start;
    function baseline(byCategory) {
      const found = new Map();
      const cat = attr(history.at(-1))[1];
      for (const group of [byCategory && categories[cat] || [], popular]) {
        for (const id of group) {
          if (!seen.has(id)) found.set(id, {id});
          if (found.size === k) return [...found.values()];
        }
      }
      return [...found.values()];
    }
    return {lgb, co:visible.slice(0,k), cat:baseline(true), pop:baseline(false), ms, count:batch.length};
  }

  for (const {history, top} of manifest.checks) {
    const {lgb} = recommend(history);
    if (lgb.length !== top.length || lgb.some((item,i) =>
      item.id !== top[i][0] || !Number.isFinite(item.score) || Math.abs(item.score-top[i][1]) > 1e-8))
      throw Error('Kết quả khác bản LightGBM gốc. Kiểm tra lại bản xuất từ notebook 06.');
  }
  return {recommend, popular, rows};
}
