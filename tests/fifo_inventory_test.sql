-- Run after supabase_schema.sql in a disposable Supabase/PostgreSQL database.
-- The test is transactional: it rolls back all test data at the end.
begin;

do $$
declare
  test_product_id bigint;
  sale record;
  replacement record;
  before_movements integer;
  before_allocations integer;
  after_movements integer;
  after_allocations integer;
begin
  insert into public.products (
    name, category, unit, stock, low_stock, box_size, buying_rate, selling_rate
  ) values (
    'FIFO test product', 'Hardware', 'piece', 0, 0, 10, 0, 20
  ) returning id into test_product_id;

  perform public.record_inventory_movement(
    test_product_id, 'in', 10, 'piece', 10, 0, 'Test User', 'Received', false
  );
  perform public.record_inventory_movement(
    test_product_id, 'in', 5, 'piece', 12, 0, 'Test User', 'Received', false
  );
  perform public.record_inventory_movement(
    test_product_id, 'in', 2, 'box', 10, 0, 'Test User', 'Received', false
  );

  select * into sale from public.record_inventory_movement(
    test_product_id, 'out', 12, 'piece', 0, 20, 'Test User', 'Sold', false
  );

  if sale.quantity_base <> 12 then
    raise exception 'Expected sale quantity_base 12, got %', sale.quantity_base;
  end if;
  if sale.derived_stock <> 23 then
    raise exception 'Expected derived stock 23, got %', sale.derived_stock;
  end if;
  if sale.fifo_cost <> 124 then
    raise exception 'Expected FIFO cost 124, got %', sale.fifo_cost;
  end if;
  if sale.revenue <> 240 then
    raise exception 'Expected revenue 240, got %', sale.revenue;
  end if;
  if sale.profit <> 116 then
    raise exception 'Expected profit 116, got %', sale.profit;
  end if;

  select * into replacement from public.record_inventory_movement(
    test_product_id, 'out', 1, 'piece', 0, 0, 'Test User', 'Damaged', true
  );
  if replacement.permanent_loss <> 0 then
    raise exception 'Vendor replacement must not produce permanent loss, got %', replacement.permanent_loss;
  end if;

  select count(*) into before_movements from public.activity_logs as l where l.product_id = test_product_id;
  select count(*) into before_allocations
    from public.inventory_batch_allocations as allocation
    join public.activity_logs as movement on movement.id = allocation.movement_id
   where movement.product_id = test_product_id;

  begin
    perform public.record_inventory_movement(
      test_product_id, 'out', 99, 'piece', 0, 20, 'Test User', 'Sold', false
    );
    raise exception 'Expected insufficient stock error';
  exception when others then
    if position('Not enough stock' in sqlerrm) = 0 then
      raise;
    end if;
  end;

  select count(*) into after_movements from public.activity_logs as l where l.product_id = test_product_id;
  select count(*) into after_allocations
    from public.inventory_batch_allocations as allocation
    join public.activity_logs as movement on movement.id = allocation.movement_id
   where movement.product_id = test_product_id;

  if before_movements <> after_movements or before_allocations <> after_allocations then
    raise exception 'Insufficient-stock request wrote partial ledger rows';
  end if;
end;
$$;

rollback;
