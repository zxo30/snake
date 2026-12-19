import test from 'node:test';
const assert = require('node:assert/strict');
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(path.resolve(fileURLToPath('.')));

const html = fs.readFileSync(path.join(__dirname, '..', 'hardware_inventory.html'), 'utf8');
const helperSource = html.slice(
  html.indexOf('    function numberOrZero(value) {'),
  html.indexOf('    function getProductStock(product) {')
);
const context = {};
vm.runInNewContext(`${helperSource}\nthis.helpers = { numberOrZero, toBaseQuantity, deriveStock, summarizeMovements, buildMovementPayload, validateProductInput };`, context);
const { toBaseQuantity, deriveStock, summarizeMovements, buildMovementPayload, validateProductInput } = context.helpers;

test('converts purchase packages into base units', () => {
  assert.equal(toBaseQuantity(2, 'box', { unit: 'piece', box_size: 100, purchase_unit: 'box' }), 200);
});

test('rejects invalid quantities and conversion sizes', () => {
  assert.throws(() => toBaseQuantity(0, 'box', { unit: 'piece', box_size: 100 }), /valid quantity/);
  assert.throws(() => toBaseQuantity(1, 'box', { unit: 'piece', box_size: 0 }), /valid quantity/);
});

test('derives stock from signed movement quantities', () => {
  const movements = [
    { product_id: 7, movement_direction: 'in', quantity_base: 200 },
    { product_id: 7, movement_direction: 'out', quantity_base: 35 },
    { product_id: 8, movement_direction: 'in', quantity_base: 900 }
  ];
  assert.equal(deriveStock(movements, 7), 165);
});

test('separates vendor-replacement claims from permanent inventory loss', () => {
  const summary = summarizeMovements([
    { movement_direction: 'in', total_amount: 1000 },
    { movement_direction: 'out', reason: 'Sold', total_amount: 800, fifo_cost: 500, profit: 300 },
    { movement_direction: 'out', reason: 'Damaged', vendor_replacement: true, fifo_cost: 120, permanent_loss: 0 },
    { movement_direction: 'out', reason: 'Damaged', vendor_replacement: false, fifo_cost: 80, permanent_loss: 80, profit: -80 }
  ]);
  assert.deepEqual(JSON.parse(JSON.stringify(summary)), {
    spent: 1000, revenue: 800, profit: 300, permanentLoss: 80, vendorClaims: 120
  });
});

test('legacy logs without finance values do not produce NaN', () => {
  const summary = summarizeMovements([{ type: 'Stock Out', desc: 'Sold old item' }]);
  assert.equal(summary.profit, 0);
  assert.equal(summary.revenue, 0);
  assert.ok(Object.values(summary).every(Number.isFinite));
});

test('builds a stock-in RPC payload with package quantity and base-unit cost', () => {
  const payload = buildMovementPayload({ id: 9, unit: 'piece', box_size: 100, buying_rate: 1200, selling_rate: 18 }, {
    direction: 'in', quantity: 2, entryUnit: 'box', reason: 'Received', vendorReplacement: false, user: 'Mom'
  });
  assert.deepEqual(payload, {
    p_product_id: 9, p_direction: 'in', p_quantity: 2, p_entry_unit: 'box',
    p_unit_cost: 12, p_unit_price: 18, p_user_name: 'Mom',
    p_reason: 'Received', p_vendor_replacement: false
  });
});

test('builds damaged stock-out payload with vendor replacement enabled', () => {
  const payload = buildMovementPayload({ id: 9, unit: 'piece', box_size: 100, buying_rate: 12, selling_rate: 18 }, {
    direction: 'out', quantity: 3, entryUnit: 'piece', reason: 'Damaged', vendorReplacement: true, user: 'Dad'
  });
  assert.equal(payload.p_vendor_replacement, true);
  assert.equal(payload.p_unit_price, 0);
});

test('rejects an invalid product conversion multiplier and keeps both rates', () => {
  assert.throws(() => validateProductInput({ buyingRate: 10, sellingRate: 15, boxSize: 0, stock: 0, lowStock: 5 }), /conversion size/);
  assert.deepEqual(validateProductInput({ buyingRate: 10, sellingRate: 15, boxSize: 100, stock: 0, lowStock: 5 }), {
    buyingRate: 10, sellingRate: 15, boxSize: 100, stock: 0, lowStock: 5
  });
});