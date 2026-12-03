/** Copy *value*, reporting whether it actually reached the clipboard. */
export async function copyToClipboard(
  value: string,
  successMessage: string,
  notify: (message: string, failed?: boolean) => void,
  // Absent outside secure contexts, whatever the DOM types claim
  clipboard: Pick<Clipboard, "writeText"> | undefined,
): Promise<void> {
  try {
    if (!clipboard) throw new Error("Clipboard API unavailable");
    await clipboard.writeText(value);
  } catch (error) {
    console.error("Copy failed:", error);
    notify("Couldn't copy to the clipboard", true);
    return;
  }
  notify(successMessage);
}
