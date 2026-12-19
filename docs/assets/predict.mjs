export function predictEncoded(model, inputs) {
  if (model.kind === "linear") {
    let estimate = model.bias;
    model.categories.forEach((weights, i) => { estimate += weights[inputs[i]] ?? 0; });
    model.numeric.forEach((weight, i) => { estimate += weight * inputs[i + model.categories.length]; });
    return estimate;
  }

  let estimate = model.bias;
  for (const tree of model.trees) {
    let node = tree[0];
    while (node.length > 1) {
      const [feature, split, left, right, missingLeft] = node;
      const value = inputs[feature];
      const categorical = Array.isArray(split);
      const missing = Number.isNaN(value) || (categorical && value < 0);
      const goesLeft = missing ? Boolean(missingLeft)
        : categorical ? Boolean((split[value >>> 5] >>> (value & 31)) & 1)
        : value <= split;
      node = tree[goesLeft ? left : right];
    }
    estimate += node[0];
  }
  return estimate;
}

export function estimateListing(data, spec, mileage) {
  const { codes, model, report } = data;
  const [vehicle, transmission, fuel, year, engine, count, median, low, high] = spec;
  if (!Number.isInteger(mileage) || mileage < low || mileage > high) {
    throw new RangeError("Mileage is outside the supported range for this configuration.");
  }
  const make = codes.vehicle[vehicle].split(" | ")[0];
  const price = predictEncoded(model, [codes.make.indexOf(make), vehicle,
    transmission, fuel, year, mileage, engine]);
  const halfWidth = report.interval.halfWidth;
  return { price: Math.max(0, price), low: Math.max(0, price - halfWidth),
    high: Math.max(0, price + halfWidth), count, median };
}
