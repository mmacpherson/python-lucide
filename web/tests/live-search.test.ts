import assert from "node:assert/strict";
import { beforeEach, mock, test } from "node:test";
import { createLiveSearch } from "../src/lib/live-search.ts";

/** A search box wired to an embedder that answers only when a test says so. */
function harness() {
  const pending = new Map<string, PromiseWithResolvers<string[] | null>>();
  const shown: string[][] = [];
  const errors: unknown[] = [];
  const search = createLiveSearch<string>({
    find: (query) => {
      const deferred = Promise.withResolvers<string[] | null>();
      pending.set(query, deferred);
      return deferred.promise;
    },
    show: (results) => shown.push(results),
    onError: (error) => errors.push(error),
  });
  async function answer(query: string, results: string[] | null = [query]) {
    pending.get(query)!.resolve(results);
    await settle();
  }
  return { search, pending, shown, errors, answer };
}

const settle = () => new Promise((resolve) => setImmediate(resolve));

beforeEach(() => {
  mock.timers.reset();
  mock.timers.enable({ apis: ["setTimeout"] });
});

test("a typed query is searched after the debounce", async () => {
  const { search, pending, shown, answer } = harness();
  search.type("be");
  search.type("bee");
  mock.timers.tick(149);
  assert.equal(pending.size, 0);
  mock.timers.tick(1);
  assert.deepEqual([...pending.keys()], ["bee"]);
  await answer("bee");
  assert.deepEqual(shown, [["bee"]]);
});

for (const [action, empty] of [
  ["clearing", (search) => search.clear()],
  ["blanking the box", (search) => search.type("  ")],
  ["running a blank query", (search) => void search.run("")],
] satisfies [string, (s: ReturnType<typeof harness>["search"]) => void][]) {
  test(`${action} keeps an in-flight search from restoring results`, async () => {
    const { search, shown, answer } = harness();
    void search.run("bee");
    empty(search);
    await answer("bee");
    assert.deepEqual(shown, [[]]);
  });

  test(`${action} drops the keystroke still being debounced`, () => {
    const { search, pending, shown } = harness();
    search.type("bee");
    empty(search);
    mock.timers.tick(1000);
    assert.equal(pending.size, 0);
    assert.deepEqual(shown, [[]]);
  });
}

test("a slow older search cannot overwrite a newer one", async () => {
  const { search, shown, answer } = harness();
  void search.run("ant");
  void search.run("bee");
  await answer("bee");
  await answer("ant");
  assert.deepEqual(shown, [["bee"]]);
});

test("an edit retires the search before it, even while debouncing", async () => {
  const { search, shown, answer } = harness();
  void search.run("ant");
  search.type("bee");
  await answer("ant");
  assert.deepEqual(shown, []);
  mock.timers.tick(1000);
  await answer("bee");
  assert.deepEqual(shown, [["bee"]]);
});

test("cancelling retires searches without touching what is shown", async () => {
  const { search, pending, shown, answer } = harness();
  void search.run("ant");
  search.type("bee");
  search.cancel();
  mock.timers.tick(1000);
  await answer("ant");
  assert.deepEqual([...pending.keys()], ["ant"]);
  assert.deepEqual(shown, []);
});

test("nothing is shown while searching isn't possible", async () => {
  const { search, shown, answer } = harness();
  void search.run("bee");
  await answer("bee", null);
  assert.deepEqual(shown, []);
});

test("only a current search reports its failure", async () => {
  const { search, pending, errors } = harness();
  void search.run("ant");
  search.clear();
  pending.get("ant")!.reject(new Error("stale"));
  void search.run("bee");
  const current = new Error("current");
  pending.get("bee")!.reject(current);
  await settle();
  assert.deepEqual(errors, [current]);
});
