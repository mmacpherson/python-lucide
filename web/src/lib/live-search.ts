export interface LiveSearchOptions<T> {
  /** Resolves to null when searching isn't possible yet. */
  find: (query: string) => Promise<T[] | null>;
  show: (results: T[]) => void;
  onError: (error: unknown) => void;
  delayMs?: number;
}

/**
 * Search-as-you-type in which only the newest intent may change the results.
 *
 * Embedding a query is slow enough to finish after the user has cleared the
 * box or asked for something else, so every such action retires the searches
 * before it. Model loading is tracked separately by the caller: typing must
 * never abandon a download.
 */
export function createLiveSearch<T>({
  find,
  show,
  onError,
  delayMs = 150,
}: LiveSearchOptions<T>) {
  let latest = 0;
  let timer: ReturnType<typeof setTimeout> | undefined;

  /** Drop the pending keystroke and any search still in flight. */
  function cancel(): void {
    clearTimeout(timer);
    latest++;
  }

  function clear(): void {
    cancel();
    show([]);
  }

  async function run(query: string): Promise<void> {
    if (!query.trim()) {
      clear();
      return;
    }
    cancel();
    const id = latest;
    try {
      const results = await find(query);
      if (id === latest && results) show(results);
    } catch (error) {
      if (id === latest) onError(error);
    }
  }

  /** Handle an edit of the search box, debouncing non-blank queries. */
  function type(query: string): void {
    if (!query.trim()) {
      clear();
      return;
    }
    // Retire the search in flight too: its results would otherwise land
    // under a box that no longer says what was searched for
    cancel();
    timer = setTimeout(() => void run(query), delayMs);
  }

  return { type, run, clear, cancel };
}
