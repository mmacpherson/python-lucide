import assert from "node:assert/strict";
import { mock, test } from "node:test";
import { copyToClipboard } from "../src/lib/clipboard.ts";

async function copy(clipboard: Parameters<typeof copyToClipboard>[3]) {
  const toasts: [string, boolean][] = [];
  await copyToClipboard(
    "bee",
    'Copied "bee"',
    (message, failed = false) => toasts.push([message, failed]),
    clipboard,
  );
  return toasts;
}

const failure = [["Couldn't copy to the clipboard", true]];

test("success is announced once the write resolves", async () => {
  const writeText = mock.fn(async (_value: string) => {});
  assert.deepEqual(await copy({ writeText }), [['Copied "bee"', false]]);
  assert.deepEqual(writeText.mock.calls[0].arguments, ["bee"]);
});

test("a rejected write is announced as a failure", async (t) => {
  t.mock.method(console, "error", () => {});
  const writeText = () => Promise.reject(new Error("denied"));
  assert.deepEqual(await copy({ writeText }), failure);
});

test("a missing clipboard API is announced as a failure", async (t) => {
  t.mock.method(console, "error", () => {});
  assert.deepEqual(await copy(undefined), failure);
});
