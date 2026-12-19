import { estimateListing } from "./predict.mjs";

const get = id => document.getElementById(id);
const integer = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 0 });
const pounds = new Intl.NumberFormat("en-GB", { currency: "GBP", style: "currency", maximumFractionDigits: 0 });
const percent = new Intl.NumberFormat("en-GB", { style: "percent", maximumFractionDigits: 1 });
const format = number => integer.format(number);
const money = value => pounds.format(value);
const rounded = value => money(Math.round(value / 100) * 100);
const controls = ["make", "model", "year", "transmission", "fuel", "engine"];
const selected = {};
const examples = [
  { full: "Ford | Fiesta", name: "Ford Fiesta" },
  { full: "Volkswagen | Golf", name: "VW Golf" },
  { full: "BMW | 3 Series", name: "BMW 3 Series" },
];
let data, choices, specification;
let activeMileage = null;
let activeExample = null;

function options(id, values, current, label = String) {
  const node = get(id);
  node.replaceChildren(...values.map(value => new Option(label(value), value)));
  const next = values.includes(current) ? current : values[0];
  node.value = next;
  return next;
}

function unique(values, compare = (a, b) => a - b) {
  return [...new Set(values)].sort(compare);
}

function setPresets() {
  get("presets").replaceChildren(...examples.flatMap(example => {
    const index = data.codes.vehicle.indexOf(example.full);
    const specs = choices.filter(spec => spec[0] === index);
    if (!specs.length) return [];
    const specimen = [...specs].sort((a, b) => b[5] - a[5])[0];
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = example.name;
    button.value = example.full;
    button.setAttribute("aria-pressed", "false");
    button.addEventListener("click", () => {
      const [vehicle, transmission, fuel, year, engine] = specimen;
      Object.assign(selected, { vehicle, transmission, fuel, year, engine, make: data.codes.make.indexOf(example.full.split(" | ")[0]) });
      activeExample = example.full;
      updateForm();
    });
    return [button];
  }));
}

function updateForm() {
  const c = data.codes;
  const product = code => c.vehicle[code].split(" | ");
  selected.make = options("make", unique(choices.map(row => c.make.indexOf(product(row[0])[0]))), selected.make, index => c.make[index]);
  let candidates = choices.filter(row => product(row[0])[0] === c.make[selected.make]);
  selected.vehicle = options("model", unique(candidates.map(row => row[0])), selected.vehicle, value => product(value)[1]);
  candidates = candidates.filter(row => row[0] === selected.vehicle);
  selected.year = options("year", unique(candidates.map(row => row[3]), (a,b) => b-a), selected.year);
  candidates = candidates.filter(row => row[3] === selected.year);
  selected.transmission = options("transmission", unique(candidates.map(row => row[1])), selected.transmission, index => c.transmission[index]);
  candidates = candidates.filter(row => row[1] === selected.transmission);
  selected.fuel = options("fuel", unique(candidates.map(row => row[2])), selected.fuel, index => c.fuelType[index]);
  candidates = candidates.filter(row => row[2] === selected.fuel);
  selected.engine = options("engine", unique(candidates.map(row => row[4])), selected.engine, n => n.toFixed(1) + " L");
  specification = candidates.find(row => row[4] === selected.engine);
  const [min, max, typical] = specification.slice(7);
  for (const id of ["miles", "mile-slider"]) {
    Object.assign(get(id), { min, max, value: typical });
  }
  get("limits").replaceChildren(...[format(min) + " mi", format(max) + " mi"].map(text => {
    const element = document.createElement("span");
    element.textContent = text;
    return element;
  }));
  const [make, model] = product(selected.vehicle);
  get("vehicle-name").textContent = `${selected.year} ${make} ${model} · ${selected.engine.toFixed(1)} L`;
  for (const button of get("presets").children) button.setAttribute("aria-pressed", String(button.value === activeExample));
  updateEstimate(typical);
}

function updateEstimate(mileage) {
  const min = specification[7], max = specification[8];
  if (!Number.isInteger(mileage) || mileage < min || mileage > max) {
    get("validation").textContent = `Enter a whole number from ${format(min)} to ${format(max)} miles.`;
    get("miles").setAttribute("aria-invalid", "true");
    get("price").textContent = "—";
    get("price-range").textContent = "—";
    activeMileage = null;
    drawCurve();
    return;
  }
  get("miles").removeAttribute("aria-invalid");
  get("validation").textContent = "";
  activeMileage = mileage;
  get("mile-slider").value = mileage;
  const result = estimateListing(data, specification, mileage);
  get("price").textContent = rounded(result.price);
  get("price-range").textContent = `${rounded(result.low)} – ${rounded(result.high)}`;
  get("cohort").textContent = `${format(result.count)} listings for this exact configuration in training · ${money(result.median)} median asking price`;
  drawCurve();
}

function drawCurve() {
  const plot = get("curve");
  const ctx = plot.getContext("2d");
  const width = plot.clientWidth, height = plot.clientHeight;
  if (!ctx || !width || !height || !specification) return;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  plot.width = Math.round(width * dpr);
  plot.height = Math.round(height * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const min = specification[7], max = specification[8];
  if (min === max) {
    get("curve-text").textContent = "Training mileage is concentrated at a single value for this configuration.";
    return;
  }
  const miles = [...new Set([
    ...Array.from({ length: 25 }, (_, i) => Math.round(min + (max - min) * i / 24)),
    ...(activeMileage !== null ? [activeMileage] : []),
  ])].sort((a,b) => a-b);
  const all = miles.map(m => [m, estimateListing(data, specification, m).price]);
  const low = Math.floor(Math.min(...all.map(d => d[1])) / 500) * 500;
  const rawHigh = Math.ceil(Math.max(...all.map(d => d[1])) / 500) * 500;
  const high = Math.max(low + 500, rawHigh);
  const x = mileage => 65 + (mileage - min) / (max - min) * (width - 77);
  const y = price => 114 - (price - low) / (high - low) * 97;
  ctx.font = "11px system-ui";
  ctx.fillStyle = "#ccded0";
  for (const price of [low, high]) {
    ctx.beginPath();
    ctx.strokeStyle = "#567267";
    ctx.moveTo(65, y(price));
    ctx.lineTo(width - 12, y(price));
    ctx.stroke();
    ctx.fillText(money(price), 0, y(price) + 4);
  }
  const label1 = format(min) + " mi", label2 = format(max) + " mi";
  ctx.fillText(label1, 65, 136);
  ctx.fillText(label2, width - 12 - ctx.measureText(label2).width, 136);
  ctx.beginPath();
  for (const [i, [m, price]] of all.entries()) ctx[i ? "lineTo" : "moveTo"](x(m), y(price));
  ctx.strokeStyle = "#d1e9a5";
  ctx.lineWidth = 2;
  ctx.stroke();
  if (activeMileage !== null) {
    const highlighted = all.find(item => item[0] === activeMileage);
    ctx.beginPath();
    ctx.fillStyle = "#f9fff4";
    ctx.arc(x(activeMileage), y(highlighted[1]), 4.4, 0, 2 * Math.PI);
    ctx.fill();
  }
  get("curve-text").textContent = `At ${format(min)} mi the estimate is ${rounded(all[0][1])}. At ${format(max)} mi it is ${rounded(all.at(-1)[1])}.`;
}

function fillEvidence(report) {
  const comparison = [
    [report.selected, report.test.mae], ["Model median baseline", report.baselineTest.mae],
  ];
  get("listing-count").textContent = format(report.flow.retainedRows);
  get("make-count").textContent = data.codes.make.length;
  get("holdout-mae").textContent = money(report.test.mae);
  get("comparison").replaceChildren(...comparison.map(([label, amount]) => {
    const row = document.createElement("div"), name = document.createElement("span"), price = document.createElement("strong");
    const track = document.createElement("i"), fill = document.createElement("span");
    name.textContent = label;
    price.textContent = money(amount);
    fill.style.width = Math.round(100 * amount / Math.max(...comparison.map(row => row[1]))) + "%";
    track.setAttribute("aria-hidden", "true");
    track.append(fill);
    row.append(name, price, track);
    return row;
  }));
  get("test-note").textContent = `Mean absolute error was ${percent.format(report.maeImprovement)} lower than the baseline on ${format(report.splits.test)} held-out listings. Model choice used the validation split.`;
  get("interval-note").textContent = `The range covered ${percent.format(report.test.coverage)} of held-out asking prices. Its ${percent.format(report.interval.target)} target was calibrated on a separate split. Error varied with the observed asking price.`;
  get("price-bands").replaceChildren(...report.byPrice.map(record => {
    const row = document.createElement("tr");
    for (const [i, value] of [record.label, format(record.rows), money(record.mae), percent.format(record.coverage)].entries()) {
      const cell = document.createElement(i ? "td" : "th");
      if (!i) cell.scope = "row";
      cell.textContent = value;
      row.append(cell);
    }
    return row;
  }));
}

async function start() {
  try {
    const response = await fetch(new URL("model.json", import.meta.url));
    if (!response.ok) throw new Error("Model unavailable.");
    data = await response.json();
    if (data.format !== 1 || !data.specs.length) throw new Error("Unexpected model format.");
    choices = data.specs;
    fillEvidence(data.report);
    setPresets();
    const defaultExample = get("presets").firstElementChild;
    if (defaultExample) defaultExample.click();
    else updateForm();
    get("fields").disabled = false;
    get("controls").addEventListener("submit", event => event.preventDefault());
    for (const control of controls) get(control).addEventListener("change", () => {
      selected[control === "model" ? "vehicle" : control] = Number(get(control).value);
      activeExample = null;
      updateForm();
    });
    get("miles").addEventListener("input", () => updateEstimate(get("miles").valueAsNumber));
    get("mile-slider").addEventListener("input", () => {
      const mileage = get("mile-slider").valueAsNumber;
      get("miles").value = mileage;
      updateEstimate(mileage);
    });
    new ResizeObserver(drawCurve).observe(get("curve"));
  } catch {
    get("vehicle-name").textContent = "The model could not load. Reload this page or review the results on GitHub.";
  }
}

start();
