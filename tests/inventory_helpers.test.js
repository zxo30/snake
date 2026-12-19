const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');

const html = fs.readFileSync(path.join(__dirname, '..', 'hardware_inventory.html'), 'utf8');
const helperSource = html.slice(
  html.indexOf('    function numberOrZero(value) {'),
  html.indexOf('    function getProductStock(product) {')
);
const context = {};
vm.runInNewContext(`${helperSource}\nthis.helpers = { numberOrZero, toBaseQuantity, deriveStock, summarizeMovements };`, context);
const { toBaseQuantity, deriveStock, summarizeMovements } = context.helpers;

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
