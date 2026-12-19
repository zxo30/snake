# FIFO Derived Inventory Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace snapshot-rate stock updates with an atomic FIFO movement ledger, derived stock, vendor-replacement handling, and base-unit conversion.

**Architecture:** Supabase PostgreSQL owns immutable movements, FIFO batches, batch allocations, and derived stock. A single RPC locks the product and applies one complete transaction. The vanilla frontend submits that RPC and renders the returned/reloaded ledger state; local fallback replays movements without treating a mutable stock field as authoritative.

**Tech Stack:** PostgreSQL/PLpgSQL, Supabase RPC, vanilla JavaScript, HTML/CSS, Node's built-in test runner if available.

**Spec:** `docs/superpowers/specs/2026-12-19-fifo-derived-inventory-design.md`

## Global Constraints

- Keep Supabase PostgreSQL and the single-file frontend in `hardware_inventory.html`.
- Stock calculations must use signed movement quantities, never client-side `products.stock` mutation.
- Sales must consume oldest available FIFO batches first.
- Stock-changing operations must be atomic and reject insufficient stock without partial writes.
- Damaged/used movements with `vendor_replacement = true` are recoverable and excluded from permanent loss.
- Box/bag entries convert to base units using a positive product multiplier.

## Review Focus

- Concurrent stock changes must serialize through a product row lock — test the RPC transaction invariant in SQL/integration tests.
- A sale spanning batches must calculate combined FIFO cost — test two incoming batches and one cross-batch sale.
- Insufficient derived stock must leave no movement or allocation rows — test rollback.
- Vendor-replacement damage must not count as permanent loss — test analysis aggregation.
- Invalid quantity/multiplier conversion must be rejected — test zero, negative, and fractional cases.

---

### Task 1: FIFO schema and movement RPC

**Files:**
- Modify: `supabase_schema.sql`
- Create: `tests/fifo_inventory_test.sql`

**Interfaces:**
- Produces RPC `public.record_inventory_movement(p_product_id bigint, p_direction text, p_quantity numeric, p_entry_unit text, p_unit_cost numeric, p_unit_price numeric, p_user_name text, p_reason text default null, p_vendor_replacement boolean default false)` returning a record with `product_id`, `quantity_base`, `derived_stock`, `fifo_cost`, `revenue`, `profit`, and `movement_id`.
- Produces view `public.product_stock` with `product_id`, `stock`, and `unit`.

- [ ] **Step 1: Write failing SQL assertions**
  - Create a temporary product and record two Stock In batches at base-unit costs 10 and 12.
  - Record a sale of 12 base units at selling price 20.
  - Assert derived stock is 3, FIFO cost is `10*10 + 12*2`, revenue is `20*12`, and profit is revenue minus FIFO cost.
  - Assert a damaged movement with vendor replacement has no permanent loss marker.
  - Assert a movement larger than derived stock raises an exception and leaves movement/allocation counts unchanged.

- [ ] **Step 2: Run the SQL test against a Supabase test database and verify it fails because the new tables/RPC do not exist.**

- [ ] **Step 3: Add migration-safe tables/columns in `supabase_schema.sql`**
  - Add movement fields needed for direction, base quantity, reason, replacement status, and financial values.
  - Create `inventory_batches` with remaining quantity and unit cost.
  - Create `inventory_batch_allocations` linking outgoing movements to consumed batches and costs.
  - Add `product_stock` derived from the signed movement ledger.
  - Add grants/RLS policies for the new tables and RPC.
  - Preserve existing data; do not fabricate missing historical quantities.

- [ ] **Step 4: Implement `record_inventory_movement(...)`**
  - Lock the product row with `FOR UPDATE`.
  - Convert entry quantity to base quantity using `box_size` only when the entry unit is not the product base unit; reject non-positive inputs and invalid conversions.
  - For Stock In, insert one FIFO batch and one positive movement.
  - For Stock Out, calculate derived availability, reject insufficient stock before writes, consume batches ordered by `created_at, id`, insert allocations, and calculate FIFO cost.
  - Calculate sales profit as revenue minus FIFO cost.
  - Calculate damage/used cost as loss only when vendor replacement is false.
  - Insert exactly one movement and return the derived result.

- [ ] **Step 5: Run the SQL test and verify all assertions pass.**

- [ ] **Step 6: Commit the schema/RPC and SQL tests.**

### Task 2: JavaScript ledger and FIFO analysis helpers

**Files:**
- Modify: `hardware_inventory.html`
- Create: `tests/inventory_helpers.test.js`

**Interfaces:**
- Produces pure helpers `toBaseQuantity(quantity, entryUnit, product): number`, `deriveStock(movements, productId): number`, and `summarizeMovements(movements): FinancialSummary` for local fallback and rendering.

- [ ] **Step 1: Write failing JavaScript tests**
  - Assert 2 boxes with `box_size = 100` become 200 base units.
  - Assert derived stock sums incoming and outgoing movements.
  - Assert vendor-replacement damage is excluded from permanent loss while ordinary damage is included.
  - Assert missing financial fields from legacy logs do not produce `NaN`.

- [ ] **Step 2: Run `node --test tests/inventory_helpers.test.js` and verify it fails because the helpers do not exist.**

- [ ] **Step 3: Add the helpers to `hardware_inventory.html` and make them testable without changing browser behavior**
  - Normalize numeric values with safe zero defaults.
  - Never read `products.stock` for derived calculations.
  - Keep FIFO cost supplied by the RPC; local fallback only replays known movement allocations.

- [ ] **Step 4: Run the helper tests and verify they pass.**

- [ ] **Step 5: Commit the helper tests and implementation.**

### Task 3: Stock In/Out UI and Supabase integration

**Files:**
- Modify: `hardware_inventory.html`
- Modify: `tests/inventory_helpers.test.js`

**Interfaces:**
- Stock modal calls `record_inventory_movement` with exact RPC parameter names from Task 1.
- Add Product form submits buying rate, selling rate, and positive conversion multiplier.

- [ ] **Step 1: Add failing tests for modal payload construction**
  - Stock In with 2 boxes sends `p_quantity: 2`, `p_entry_unit: 'box'`, and the product's base-unit cost.
  - Damaged Stock Out with the vendor toggle sends `p_vendor_replacement: true`.
  - Add Product rejects a zero conversion multiplier and includes both rates in its payload.

- [ ] **Step 2: Run the tests and verify they fail because the new payload/helper functions do not exist.**

- [ ] **Step 3: Update the Add Product form**
  - Add buying rate, selling rate, base-unit label, and purchase conversion multiplier fields.
  - Validate non-negative rates and a positive multiplier.
  - Insert the new product without using starting stock as a direct authoritative stock write; if starting stock is entered, immediately create an opening movement through the same RPC.

- [ ] **Step 4: Update the Stock modal and submit handler**
  - Show entry unit and conversion preview for Stock In.
  - Show vendor replacement toggle for Damaged/Used reasons.
  - Call the atomic RPC and only then reload products, movements, and analysis from Supabase.
  - On RPC failure, show a visible error and do not mutate local stock.

- [ ] **Step 5: Update cloud log mapping**
  - Preserve `quantity`, `unit_price`, `total_amount`, `profit`, `reason`, `vendor_replacement`, and movement identifiers when loading.
  - Render derived stock from the movement/view response.

- [ ] **Step 6: Run helper tests and manually exercise Stock In, sale, damage replacement, and insufficient stock.**

- [ ] **Step 7: Commit the UI/integration changes.**

### Task 4: Derived analysis and migration verification

**Files:**
- Modify: `hardware_inventory.html`
- Modify: `supabase_schema.sql`
- Create: `tests/inventory_migration_test.sql`

**Interfaces:**
- Analysis tab consumes movement summaries and displays spent, revenue, FIFO gross profit, recoverable vendor claims, permanent loss, margin, and derived current stock.

- [ ] **Step 1: Write failing migration assertions**
  - Existing products remain present after rerunning the schema.
  - Existing logs remain readable.
  - Legacy logs with null financial fields are excluded from FIFO calculations without crashing.
  - Re-running the schema does not duplicate policies, batches, or sample products.

- [ ] **Step 2: Run migration assertions and verify failure against the pre-migration schema.**

- [ ] **Step 3: Update analysis rendering**
  - Replace current-rate profit aggregation with persisted FIFO result fields.
  - Add separate cards for permanent inventory loss and vendor-replacement claims.
  - Show a clear “derived from movements” label.

- [ ] **Step 4: Run SQL migration tests, JavaScript tests, and a browser smoke test.**
  - Verify the page loads, navigation works, a stock-in conversion appears correctly, a sale updates derived stock, and concurrent submissions do not overwrite stock.

- [ ] **Step 5: Commit the completed feature.**
