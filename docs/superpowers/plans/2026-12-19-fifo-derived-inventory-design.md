# FIFO Derived Inventory Design

## Intent
Make the hardware inventory ledger reliable for You, Mom, and Dad: stock is calculated from movements, sales use FIFO purchase costs, damaged items can be marked for vendor replacement, and boxes/bags can be entered as base-unit quantities.

## Goals
- Store every inventory movement as the source of truth.
- Consume oldest purchase batches first and calculate actual cost/profit per sale.
- Prevent concurrent stock updates from overwriting each other.
- Record damaged/used items separately from sales and support a vendor-replacement flag.
- Let products define a conversion multiplier for purchase units such as boxes or bags.
- Keep the existing single-file frontend and Supabase deployment path.

## Non-goals
- Payment processing, customer accounts, supplier accounts, or full accounting.
- Reconstructing historical FIFO batches that were not recorded before this change; existing stock will be represented by an explicit opening-balance movement at zero cost unless the user later imports batch data.
- Multiple currencies or multi-location inventory.

## Constraints
- Supabase PostgreSQL remains the shared backend.
- The browser remains vanilla JavaScript in `hardware_inventory.html`.
- Existing tables should be migrated safely with `alter table ... add column/table if not exists` patterns.
- All stock-changing operations must be atomic in PostgreSQL.

## Approaches
1. **Current product snapshot rates:** retain `products.stock` and current buying/selling rates. Simple, but cannot produce FIFO profit or prevent race conditions. Rejected.
2. **Movement ledger plus FIFO batches in PostgreSQL (recommended):** movements are immutable records; incoming movements create batch rows; a transaction locks the product and consumes oldest available batches for outgoing movements. Stock is derived from signed movement quantities. This fits Supabase and gives reliable concurrent behavior without adding a backend service.
3. **Client-side FIFO with local batches:** easier to prototype, but concurrent family devices can diverge and a malicious/stale client can corrupt cost calculations. Rejected for shared stock.

## Design
### Database
- Add `movement_type`, `quantity_base`, `unit_cost`, `unit_price`, `reason`, `vendor_replacement`, and `created_at` semantics to the activity ledger, preserving existing columns for compatibility.
- Add `inventory_batches`: one row per incoming batch with `quantity_received`, `quantity_remaining`, `unit_cost`, and creation order.
- Treat `activity_logs` as the movement ledger. A stock-in movement has positive base quantity; a stock-out movement has negative base quantity. Opening inventory is seeded as a zero-cost opening movement only when needed.
- Add a view or RPC that derives current stock by summing signed movement quantities per product.
- Replace `change_stock` with one atomic RPC that locks the product, validates available derived stock, creates/updates FIFO batch records, consumes oldest batches, and writes the movement and allocation details. It returns the new derived stock and calculated cost/profit.
- A damaged/used movement has no revenue. If `vendor_replacement` is true, it is marked as pending/recoverable and excluded from permanent loss; otherwise its FIFO cost is included as inventory loss.
- Keep `products.stock` only as a compatibility/cache field during migration, then stop using it in application calculations. The derived view/RPC is authoritative.

### Frontend
- Add buying and selling rate inputs to the Add Product form.
- In Stock In, ask for entry quantity and entry unit. Convert purchase units to base units using `box_size` (for example, 2 boxes × 100 pieces = 200 pieces) and record the batch unit cost in base-unit terms.
- In Stock Out, show derived available stock and allow the reason choices. When reason is Damaged/Used, show a Vendor Replacement toggle. Sales show the selling rate; FIFO cost comes back from the RPC.
- Remove client-side stock mutation as the authority. Submit the RPC, then reload products and logs from Supabase; local mode uses the same movement-replay helper and never silently overwrites shared data.
- Analysis uses persisted movement totals, FIFO cost, vendor-replacement status, and derived stock. It must preserve financial fields when cloud logs are loaded.

### Migration
- Existing logs without quantity/rate data remain visible but are excluded from FIFO profit calculations rather than being invented.
- Existing product stock is preserved through a one-time opening movement at zero cost, documented in the SQL comments.

## Review focus
- Two family members sell/add stock at the same time: one operation must not overwrite the other.
- A sale spans multiple purchase batches: FIFO cost must combine oldest batches in order.
- A sale requests more than derived available stock: the entire operation must fail without a partial ledger entry.
- A damaged item marked for vendor replacement: it must not appear as a permanent loss.
- Box/bag quantity conversion: fractional base units and invalid/non-positive multipliers must be rejected.

## What's left to the builder
Implement the schema migration and RPC first, add unit/integration tests for FIFO and concurrency-sensitive invariants, then update the single-file UI and run browser-level smoke checks. No other product features should be bundled into this change.
