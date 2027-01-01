const icons = {
  search:'<circle cx="10.8" cy="10.8" r="7.3"/><path d="m16.4 16.4 4.4 4.4"/>',
  bag:'<path d="M5.4 7.5h13.2a1 1 0 0 1 1 1l1 10a2.4 2.4 0 0 1-2.4 2.6H5.8a2.4 2.4 0 0 1-2.4-2.6l1-10a1 1 0 0 1 1-1Z"/><path d="M8.5 10V6a3.5 3.5 0 0 1 7 0v4"/>',
  heart:'<path d="M20.8 5.3a5.6 5.6 0 0 0-7.9 0L12 6.2l-.9-.9a5.6 5.6 0 0 0-7.9 8l8.8 8 8.8-8a5.6 5.6 0 0 0 0-8Z"/>',
  left:'<path d="m14.5 6-6 6 6 6"/>', right:'<path d="m9.5 6 6 6-6 6"/>',
  arrow:'<path d="M4 12h16m-6-6 6 6-6 6"/>',
  plus:'<path d="M5 12h14M12 5v14"/>', minus:'<path d="M5 12h14"/>',
  close:'<path d="m6 6 12 12M18 6 6 18"/>',
  check:'<path d="m5 12 4 4L19 6"/>',
  sliders:'<path d="M3 7h3m5 0h10M3 17h10m5 0h3"/><circle cx="8.5" cy="7" r="2.5"/><circle cx="15.5" cy="17" r="2.5"/>',
  activity:'<path d="M2 12h5l3-9 4 18 3-9h5"/>',
  reset:'<path d="M3 5v5h5M3 10a9 9 0 1 1 1 7"/>',
  spark:'<path d="M9.7 3.8c.8 5.7 2.9 8 8.8 8.8-5.9.9-8 3-8.8 8.9-.9-5.9-3-8-8.9-8.9 5.9-.8 8-3.1 8.9-8.8Z" fill="currentColor" stroke="none"/><path d="M19 2v6m-3-3h6M18 17v4m-2-2h4"/>',
  bin:'<path d="M3 6h18M9 6V3h6v3m-9 0 1 15h10l1-15M10 10v7m4-7v7"/>',
};
const icon = (key, size=20) => `<svg aria-hidden="true" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">${icons[key]}</svg>`;
const logo = `<svg width="35" height="38" viewBox="0 0 36 39" fill="none" aria-hidden="true">
  <path d="M11 13V9a7 7 0 0 1 14 0v4" stroke="#fa5424" stroke-width="3.3"/>
  <path d="M3.1 12A4.4 4.4 0 0 1 7.5 8.5h21a4.4 4.4 0 0 1 4.4 3.5l2 18.5A6 6 0 0 1 29 37H7a6 6 0 0 1-5.9-6.5Z" fill="#fa5424"/>
  <path d="M10.8 21a7.5 7.5 0 0 0 14.4 0" stroke="white" stroke-width="3" stroke-linecap="round"/></svg>`;
const productTypes = [
  ['Tai nghe Aura Pro', 'Âm thanh', 1290, 'Đệm tai mềm và thiết kế ôm trọn vành tai.'],
  ['Đồng hồ Mint Fit', 'Công nghệ', 890, 'Dây đeo mềm, mặt vuông bo tròn và sắc xanh dịu.'],
  ['Máy ảnh Instapic', 'Công nghệ', 1590, 'Ghi lại khoảnh khắc trên những tấm ảnh lấy liền.'],
  ['Giày Nova Air', 'Thời trang', 749, 'Thân giày nhẹ, đế êm và điểm nhấn màu tím nhạt.'],
  ['Balo Urban Day', 'Phụ kiện', 459, 'Dáng gọn với ngăn ngoài tiện dụng cho ngày bận rộn.'],
  ['Loa Mono Mini', 'Âm thanh', 690, 'Loa nhỏ gọn với mặt lưới màu kem, vừa vặn góc làm việc.'],
  ['Kính mát Orbit', 'Phụ kiện', 329, 'Gọng tròn đen với cầu kính mảnh phong cách cổ điển.'],
  ['Tai nghe Buds Pop', 'Âm thanh', 599, 'Tai nghe không dây kèm hộp sạc màu hồng san hô.'],
  ['Bình giữ nhiệt Moss', 'Đời sống', 359, 'Quai cầm lớn, nắp trượt và lớp phủ xanh mờ.'],
  ['Đèn bàn Lumi', 'Đời sống', 429, 'Đèn dáng nấm với chụp tròn nổi bật cho góc đọc sách.'],
  ['Bàn phím Key75', 'Công nghệ', 1190, 'Bố cục gọn, phối màu retro với phím nhấn màu cam.'],
  ['Máy ảnh Focus X', 'Công nghệ', 6590, 'Dáng máy cổ điển, thân máy nhỏ gọn cho chuyến đi xa.'],
  ['Túi đeo chéo Terra', 'Thời trang', 519, 'Túi nắp gập tông nâu ấm với dây đeo mảnh.'],
  ['Mũ lưỡi trai Sky', 'Thời trang', 189, 'Màu xanh nhạt, vành cong và dây điều chỉnh phía sau.'],
  ['Tai nghe Echo Max', 'Âm thanh', 1690, 'Khung gập linh hoạt, đệm tai dày và tông xám than.'],
  ['Chuột Cloud Lite', 'Công nghệ', 399, 'Chuột không dây dáng cong, bề mặt trắng mờ.'],
];
const algorithms = {lgb:'LightGBM', co:'Co-visitation', cat:'Cùng danh mục', pop:'Phổ biến 7 ngày'};
const format = n => n.toLocaleString('vi-VN');
const price = p => format(p) + ' ₫';
const clean = s => s.toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g,'').replaceAll('đ','d').trim();
const circle = (doIt, label, glyph, extra='') => `<button class="circle" aria-label="${label}" title="${label}" data-do="${doIt}" ${extra}>${icon(glyph,18)}</button>`;

async function mount(root, data) {
  root.dataset.mounted = 'true';
  try {
    const api = await engine(data);
    storefront(root, data, api);
    root.dataset.ready = 'true';
  } catch (e) {
    root.textContent = 'Không thể tải mô hình. ' + e.message;
    console.error(e);
  }
}

function storefront(root, data, api) {
  const $ = selector => root.querySelector(selector);
  const {manifest, evaluation, benchmark, cold} = data;
  const {rows, popular, recommend} = api;
  const state = {events:[], cart:new Map(), hearts:new Set(), algo:'lgb', k:20, hide:false,
    start:0, category:'Tất cả', page:'home', sort:'hot', limit:15, tab:'session', example:0};
  const cover = [461686,546,219512,257040,368488,441852,190000,384302,66752,38175,417927,455183,234255,312728,65273,320130];
  const special = new Map(cover.map((id,i) => [id,i]));
  const extras = new Map();
  for (const example of cold.examples) {
    extras.set(example.id,example);
    for (const x of example.matches) if (x.new) extras.set(x.id,x);
  }
  const all = [...popular,...extras.keys()].filter((id,i) => i<popular.length || !rows.has(id));
  const kind = id => special.get(id) ?? (Math.imul((id ^ id>>>8), 2654435761) >>> 28);
  const cost = id => (productTypes[kind(id)][2] + (special.has(id) ? 0 : id%9 * 10)) * 1000;
  const name = id => productTypes[kind(id)][0] + (special.has(id) ? '' : ' · ' + id);
  const category = id => rows.get(id)?.[1] ?? extras.get(id)?.category ?? -1;
  const photo = id => `<span class="photo" aria-hidden="true" style="background-position:${kind(id)%4*100/3}% ${Math.floor(kind(id)/4)*100/3}%"></span>`;
  const count = () => [...state.cart.values()].reduce((n,v) => n+v,0);
  const total = () => [...state.cart].reduce((n,[i,v]) => n+v*cost(i),0);
  const form = () => state.events.map(x=>x.id);
  let results, timer, focused, quantity = 1, query = '', found = [], lastSlide;
  const departments = ['Tất cả',...new Set(productTypes.map(x=>x[1]))];
  root.innerHTML = `
    <header><div class="wrap head">
      <button class="logo" data-do="home" aria-label="Sloppee trang chủ">${logo}Sloppee</button>
      <nav><button class="on" data-do="home">Khám phá</button><button data-do="catalog">Sản phẩm</button><button data-do="favorites">Yêu thích<span id="favNumber"></span></button></nav>
      <div class="search">${icon('search')}<input type="search" aria-label="Tìm kiếm sản phẩm" placeholder="Tìm tên sản phẩm, mã ID…" autocomplete="off"><kbd>/</kbd></div>
      <button class="model" data-do="model" aria-label="Mô hình">${icon('activity')}<span>Mô hình</span></button>
      <button data-do="cart" aria-label="Giỏ hàng" class="cart">${icon('bag',24)}<b id="qty"></b></button>
    </div></header>
    <main class="wrap">
      <section id="hero">
        <div class="campaign"><div class="eyebrow"><i></i> AURA PRO &nbsp; / &nbsp; AUDIO</div>
        <h1>Bật chất riêng<span>.</span></h1>
        <p>Tai nghe không dây Aura Pro</p>
        <button class="dark" data-do="view" data-id="461686">Khám phá ngay ${icon('arrow',18)}</button></div>
        <button class="spot" data-do="view" data-id="461686" aria-label="Xem tai nghe Aura Pro">${icon('plus')}</button>
      </section>
      <section id="recs">
        <div class="sectionHead"><div class="heading"><h2>${icon('spark',27)}Gợi ý cho bạn</h2><button class="chip" data-do="model" id="status"></button></div>
        <div class="controls"><button class="adjust" data-do="settings" aria-label="Tùy chỉnh gợi ý">${icon('sliders',18)}<span>Tùy chỉnh</span></button>
        ${circle('prev','Gợi ý trước','left')+circle('next','Gợi ý tiếp theo','right')}</div></div>
        <div id="feed" class="grid"></div><div id="pager"></div>
      </section>
      <section id="shelf">
        <div class="sectionHead"><h2 id="catalogTitle">Khám phá sản phẩm</h2>
          <select id="sort" aria-label="Sắp xếp"><option value="hot">Phổ biến</option><option value="low">Giá tăng dần</option><option value="high">Giá giảm dần</option></select></div>
        <div id="filters" class="pills"></div><div class="grid" id="products"></div><div class="center" id="more"></div>
      </section>
      <footer><strong>Sloppee</strong><span>Demo học máy · Dữ liệu Retailrocket · Tên, ảnh và giá minh họa</span><button data-do="about">Về mô hình ${icon('arrow',15)}</button></footer>
    </main>
    <dialog aria-labelledby="dialogTitle"></dialog><div id="toast" role="status"></div>`;

  const dialog = $('dialog');
  const search = $('input');
  const perPage = () => root.clientWidth < 640 ? 2 : root.clientWidth < 920 ? 3 : root.clientWidth < 1130 ? 4 : 5;
  function notify(msg) {
    const t = $('#toast');
    t.textContent = msg;
    t.classList.add('show');
    clearTimeout(timer);
    timer = setTimeout(() => t.classList.remove('show'),2200);
  }
  function card(id) {
    const liked = state.hearts.has(id);
    return `<article data-item="${id}">
      <button data-do="view" data-id="${id}" class="product">
        <span class="picture">${photo(id)}</span><span class="name">${name(id)}</span>
        <strong>${price(cost(id))}</strong>
      </button>
      <button aria-label="${liked?'Bỏ yêu thích':'Yêu thích'} ${name(id)}" aria-pressed="${liked}" class="love" data-do="heart" data-id="${id}">${icon('heart',17)}</button>
      <button aria-label="Thêm ${name(id)} vào giỏ" class="add" data-do="add" data-id="${id}">${icon('plus',19)}</button>
    </article>`;
  }
  function updateCount() {
    $('#qty').textContent = count();
    $('#favNumber').textContent = state.hearts.size ? ` (${state.hearts.size})` : '';
  }
  function feed(fresh=true) {
    if (fresh) {
      results = recommend(form(),state.k,state.hide);
      state.start = 0;
    }
    const recs = results[state.algo], size = perPage();
    const pages = Math.ceil(recs.length / size);
    state.start = Math.min(pages-1, state.start);
    lastSlide = size;
    $('#feed').innerHTML = recs.slice(state.start*size, (state.start+1)*size).map(x=>card(x.id)).join('');
    $('#status').innerHTML = `<i></i>${algorithms[state.algo]}${state.events.length ? ' · '+state.events.length+' lượt' : ''}`;
    $('#pager').innerHTML = Array.from({length:pages},(_,i)=>`<button class="${i===state.start?'active':''}" data-do="slide" data-id="${i}" aria-label="Trang gợi ý ${i+1}"></button>`).join('');
    for (const a of ['prev','next']) $('[data-do="'+a+'"]').disabled = pages<=1;
  }
  function record(id, action) {
    state.events.push({id,action});
    state.events = state.events.slice(-50);
    feed();
  }
  const words = productTypes.map(([title,cat])=>clean(title+' '+cat));
  function catalog(rebuild=true) {
    const fav = state.page==='favorites';
    const home = !fav && !query;
    $('#hero').hidden = $('#recs').hidden = !home;
    $('nav [data-do="favorites"]').classList.toggle('on',fav);
    $('nav [data-do="home"]').classList.toggle('on',home);
    if (rebuild) {
      state.limit = 15;
      const parts = query.replace(/^#/,'').split(/\s+/);
      const exact = /^\d+$/.test(parts[0]) && parts.length === 1;
      const pool = fav ? [...state.hearts] : all;
      found = pool.filter(id => (state.category==='Tất cả' || productTypes[kind(id)][1]===state.category) &&
        (!query || (exact ? String(id)===parts[0] : parts.every(s => words[kind(id)].includes(s) || String(id)===s))));
      if (state.sort!=='hot') found.sort((a,b)=>(cost(a)-cost(b))*(state.sort==='low'?1:-1));
    }
    $('#catalogTitle').textContent = fav ? 'Yêu thích ('+found.length+')' : query ? 'Kết quả ('+format(found.length)+')' : 'Khám phá sản phẩm';
    $('#filters').innerHTML = departments.map((c,i)=>`<button class="${c===state.category?'selected':''}" data-do="filter" data-id="${i}">${c}</button>`).join('');
    $('#products').innerHTML = found.slice(0,state.limit).map(card).join('') ||
      `<div class="empty">${icon(fav?'heart':'search',32)}<h3>${fav&&!state.hearts.size?'Chưa có sản phẩm yêu thích':'Không tìm thấy sản phẩm'}</h3><button data-do="home" class="dark">Xem sản phẩm</button></div>`;
    $('#more').innerHTML = found.length>state.limit ? '<button class="outline" data-do="more">Xem thêm sản phẩm</button>' : '';
  }
  function openBox(title,markup,style='panel') {
    dialog.className=style;
    dialog.innerHTML = `<div class="dialogHead"><h2 id="dialogTitle">${title}</h2>${circle('close','Đóng','close')}</div>${markup}`;
    if (!dialog.open) dialog.showModal();
    dialog.scrollTop=0;
  }
  const tiny = id => `<button class="tile" data-do="view" data-id="${id}" aria-label="${name(id)}">${photo(id)}</button>`;
  const row = (id,detail,end='') => `<div class="line">${tiny(id)}<div><button class="label" data-do="view" data-id="${id}">${name(id)}</button><small>${detail}</small></div>${end}</div>`;
  const stepper = (id,n,action) => `<div class="stepper">${circle(action+'Down','Giảm số lượng','minus',`data-id="${id}" ${n===1?'disabled':''}`)}<b>${n}</b>${circle(action+'Up','Tăng số lượng','plus',`data-id="${id}" ${n===99?'disabled':''}`)}</div>`;
  function product(id) {
    focused=id;
    const [,cat,,about] = productTypes[kind(id)];
    const inList = results.lgb.find(x=>x.id===id);
    openBox('Chi tiết sản phẩm',`<div class="details"><div class="picture">${photo(id)}</div>
      <div><small>${cat} &nbsp; / &nbsp; ID ${id}</small><h2>${name(id)}</h2><strong>${price(cost(id))}</strong>
      <p>${about}</p><div id="amount">${stepper(id,quantity,'qty')}</div>
      <button class="accent wide" data-do="buy" data-id="${id}">${icon('bag',19)}Thêm vào giỏ</button>
      <button class="sub wide" data-do="model">${icon('activity',17)} Xem gợi ý sau tương tác</button>
      <small>Minh họa · Danh mục gốc ${category(id)<0?'chưa rõ':'#'+category(id)}${inList?' · Điểm mới '+inList.score.toFixed(3):''}</small></div></div>`,'dialogProduct');
  }
  function cart() {
    const list = [...state.cart].map(([id,n])=>row(id,price(cost(id)*n),stepper(id,n,'cart')+circle('remove','Xóa sản phẩm','bin',`data-id="${id}"`))).join('');
    openBox(`Giỏ hàng (${count()})`, list ? list + `<div class="summary"><b>Tổng cộng</b><strong>${price(total())}</strong></div><button data-do="pay" class="accent wide">Đặt hàng mô phỏng ${icon('arrow',18)}</button><p>Demo không thu tiền và không gửi đơn hàng.</p>` :
      `<div class="empty">${icon('bag',36)}<h3>Giỏ hàng đang trống</h3><button class="dark" data-do="home">Khám phá sản phẩm</button></div>`);
  }
  function add(id, n) {
    const was = state.cart.get(id)||0;
    if (was+n>99) { dialog.close(); notify('Tối đa 99 sản phẩm mỗi mã');return; }
    state.cart.set(id,was+n);
    record(id,'Thêm giỏ');updateCount();dialog.close();notify('Đã thêm vào giỏ hàng');
  }

  function inspector(tab) {
    state.tab = tab;
    const tabs = {session:'Phiên xem', compare:'So sánh', cold:'Mã mới', scores:'Đánh giá'};
    const switcher = `<div class="pills tabs">${Object.entries(tabs).map(([t,s])=>`<button class="${tab===t?'selected':''}" data-do="tab" data-tab="${t}">${s}</button>`).join('')}</div>`;
    const note = `<p class="muted">LightGBM · ${manifest.trees} cây · ${results.count} ứng viên · ${results.ms.toFixed(2)} ms trên máy này</p>`;
    let body;
    if (tab==='session') {
      body = `<div class="fields"><label>Thuật toán<select id="algo">${Object.entries(algorithms).map(([a,s])=>`<option value="${a}" ${a===state.algo?'selected':''}>${s}</option>`).join('')}</select></label>
        <label>Số gợi ý<select id="topk">${[5,10,20].map(n=>`<option ${n===state.k?'selected':''}>${n}</option>`).join('')}</select></label></div>
        <label class="check"><input id="hide" type="checkbox" ${state.hide?'checked':''}>Ẩn sản phẩm đã tương tác</label>
        <p>${['pop','cat'].includes(state.algo)?'Hai baseline phổ biến luôn bỏ mã đã xem.':'Mặc định cho phép xem lại vì mục tiêu là dự đoán tương tác tiếp theo.'}</p>
        <div class="summary"><h3>Lịch sử (${state.events.length}/50)</h3><button class="text" data-do="reset">${icon('reset',16)} Xóa lịch sử</button></div>
        <p>Chọn một sản phẩm hoặc thêm vào giỏ để xem thứ tự thay đổi. Mỗi tương tác cung cấp một mã sản phẩm cho mô hình.</p>
        <button class="dark wide" data-do="sample">Thử phiên mẫu ${icon('arrow',16)}</button>
        ${state.events.slice().reverse().map(e=>row(e.id,e.action+' · #'+e.id)).join('')}`;
    } else if (tab==='compare') {
      body = `<p>Cùng phiên và cùng tập ứng viên. So sánh thứ tự trước và sau khi xếp hạng. Điểm LightGBM là tổng giá trị lá, có thể âm.</p>
        <div class="duo">${['co','lgb'].map(key=>`<section><h3>${algorithms[key]}</h3>${results[key].map((x,j)=>`<button class="compare" data-do="view" data-id="${x.id}"><b>${j+1}</b><div><span>#${x.id}</span><small>${key==='lgb'?x.score.toFixed(3)+' · từ #'+x.rank:x.repeat?'Đã tương tác':x.co?'Xem cùng':'Phổ biến'}</small></div></button>`).join('')}</section>`).join('')}</div>`;
    } else if (tab==='scores') {
      const {before,after,last_only} = benchmark.metrics;
      const measure = (title,n,why) => `<div class="measure"><div><b>${title}</b><strong>${n.toFixed(4)}</strong></div><small>${why}</small></div>`;
      body = `<h3>Dự đoán tương tác cuối</h3><p>${format(benchmark.hits)} / ${format(benchmark.sessions)} phiên test trúng Top 20. Đánh giá gốc cho phép lặp sản phẩm, độc lập với tùy chỉnh hiển thị.</p>
        ${measure('Recall@20',after['Recall@20'],'Mốc kỳ vọng ≥ 0,36')}
        ${measure('MRR@20',after['MRR@20'],'Trước xếp hạng '+before['MRR@20'].toFixed(4)+' · cùng '+manifest.width+' ứng viên')}
        ${measure('NDCG@20',after['NDCG@20'],'Trước xếp hạng '+before['NDCG@20'].toFixed(4))}
        <p>Chỉ dùng sản phẩm cuối, đồng xuất hiện đạt MRR@20 ${last_only['MRR@20'].toFixed(4)}. Mốc tham khảo dùng 23.374 phiên, khác cách chia ở đây.</p>
        <h3>Về bộ dữ liệu</h3><p>Retailrocket Ecommerce Dataset · CC BY-NC-SA 4.0. Chỉ mục có ${format(manifest.catalog)} mã train. Tên, ảnh, nhóm hàng và giá chỉ để minh họa. Điểm số dựa trên mã gốc. Không gửi dữ liệu phiên ra ngoài.</p>`;
    } else {
      const e = cold.examples[state.example];
      body = `<h3>Sản phẩm chưa có trong train</h3>
        <p>Sáu ví dụ theo dữ liệu Retailrocket. Ưu tiên thuộc tính tương tự và cùng danh mục, sau đó mở rộng sang các nhánh cùng cha. Danh sách này độc lập với LightGBM.</p>
        <select id="example" aria-label="Mã mới">${cold.examples.map((x,i)=>`<option value="${i}" ${i===state.example?'selected':''}>Mã #${x.id} · Danh mục ${x.category} / cha ${x.parent}</option>`).join('')}</select>
        ${row(e.id,'Mã truy vấn · chưa có trong train')}
        <h3>20 sản phẩm tương tự</h3>
        ${e.matches.map(m=>row(m.id,`#${m.id} · ${m.category===e.category?'Cùng danh mục':'Cùng danh mục cha'}${m.sameAttr?' · Khớp thuộc tính 6':''}`,m.new?'<b class="new">Mới</b>':'')).join('')}`;
    }
    openBox('Mô hình gợi ý',switcher+note+body);
  }

  function navigate(place) {
    dialog.close();
    state.page = place==='favorites' ? place : 'home';
    query = search.value = '';
    state.category = 'Tất cả';
    catalog();
    (place==='catalog'?$('#shelf'):root).scrollIntoView({behavior:'instant'});
  }
  root.addEventListener('click',e=>{
    const btn=e.target.closest('button[data-do]');
    if(!btn) return;
    const a=btn.dataset.do, id=Number(btn.dataset.id);
    switch (a) {
      case 'home': case 'catalog': case 'favorites': navigate(a); break;
      case 'cart': cart();break;
      case 'model':case 'settings': inspector('session');break;
      case 'tab': inspector(btn.dataset.tab);break;
      case 'about': inspector('scores');break;
      case 'close': dialog.close();break;
      case 'reset': state.events=[];feed();inspector('session');break;
      case 'sample':
        state.events=[461686,218794,461686].map(id=>({id,action:'Xem mẫu'}));
        state.algo='lgb';state.hide=false;feed();navigate('home');$('#recs').scrollIntoView();notify('Đã áp dụng phiên mẫu · 3 lượt');break;
      case 'view': quantity=1;record(id,'Xem');product(id);break;
      case 'add': add(id,1);break;
      case 'buy': add(id,quantity);break;
      case 'qtyUp': case 'qtyDown':
        quantity+=a==='qtyUp'?1:-1; $('#amount').innerHTML=stepper(focused,quantity,'qty');break;
      case 'cartUp': case 'cartDown':
        state.cart.set(id,state.cart.get(id)+(a==='cartUp'?1:-1));cart();updateCount();break;
      case 'remove': state.cart.delete(id);cart();updateCount();break;
      case 'pay':
        for(const key of state.cart.keys()) state.events.push({id:key,action:'Đặt mô phỏng'});
        state.events=state.events.slice(-50);state.cart.clear();updateCount();feed();
        openBox('Đã mô phỏng đặt hàng',`<p>Giỏ hàng đã được làm trống và gợi ý vừa cập nhật. Không có giao dịch thật.</p><button class="dark wide" data-do="home">Tiếp tục khám phá</button>`);break;
      case 'heart':
        if (state.hearts.has(id)) state.hearts.delete(id); else state.hearts.add(id);
        feed(false);updateCount();catalog(state.page==='favorites');break;
      case 'filter': state.category=departments[id];catalog();break;
      case 'more':state.limit+=15;catalog(false);break;
      case 'next':case 'prev':case 'slide': {
        const pages=Math.ceil(state.k/perPage());
        state.start=a==='slide'?id:(state.start+(a==='prev'?-1:1)+pages)%pages;
        feed(false);break;
      }
    }
  });
  root.addEventListener('change',e=>{
    const value=e.target.value;
    switch(e.target.id){
      case 'sort': state.sort=value;catalog();return;
      case 'example':state.example=+value;inspector('cold');return;
      case 'algo':state.algo=value;break;
      case 'topk':state.k=+value;break;
      case 'hide':state.hide=e.target.checked;break;
      default:return;
    }
    feed();inspector('session');
  });
  search.addEventListener('input',()=>{
    query=clean(search.value);
    if (query) state.page='home';
    state.category='Tất cả';catalog();
  });
  search.addEventListener('keydown',e=>{if(e.key==='Escape'){search.value=query='';catalog();search.blur();}});
  dialog.addEventListener('click',e=>{
    if(e.target!==dialog) return;
    const rect=dialog.getBoundingClientRect();
    if(e.clientX<rect.left || e.clientX>rect.right || e.clientY<rect.top || e.clientY>rect.bottom) dialog.close();
  });
  document.addEventListener('keydown',e=>{
    if (e.key==='/' && root.isConnected && !dialog.open && !e.composedPath().includes(search)) {
      e.preventDefault();search.focus();
    }
  });
  new ResizeObserver(()=>{if(perPage()!==lastSlide)feed(false);}).observe(root);
  updateCount();feed();catalog();
}
