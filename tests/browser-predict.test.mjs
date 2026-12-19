import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { estimateListing, predictEncoded } from "../docs/assets/predict.mjs";

const read = relative => JSON.parse(readFileSync(new URL(relative, import.meta.url), "utf8"));
const data = read("../docs/assets/model.json");
const fixtures = read("./parity.json");

test("browser prediction matches Python on all published fixtures", () => {
  assert.ok(fixtures.length > 200);
  for (const { encoded, expected } of fixtures) {
    const actual = predictEncoded(data.model, encoded);
    assert.ok(Math.abs(actual - expected) < .001, JSON.stringify({ encoded, expected, actual }));
  }
});

test("the estimator rejects unsupported mileage and preserves the uncertainty band", () => {
  const candidate = data.specs.find(item => item[8] > item[7]);
  assert.throws(() => estimateListing(data, candidate, candidate[7] - 1), RangeError);
  assert.throws(() => estimateListing(data, candidate, NaN), RangeError);
  const sentence = estimateListing(data, candidate, candidate[9]);
  assert.ok(sentence.low <= sentence.price && sentence.price <= sentence.high);
  assert.equal(sentence.count, candidate[5]);
  assert.ok(sentence.median > 0);
});
