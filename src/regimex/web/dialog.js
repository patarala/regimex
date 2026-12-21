import {$} from "./ui.js";

// Some role-based clients traverse the background of a native modal. Hide
// it only after focus enters the dialog and restore it before focus returns.
const background = ["skip-link", "workspace-header", "main-content"];

export function openDialog(dialog) {
  dialog.showModal();
  for (const id of background) $(id)?.setAttribute("aria-hidden", "true");
}

export function closeDialog(dialog) {
  if (!dialog.open) return;
  for (const id of background) $(id)?.removeAttribute("aria-hidden");
  dialog.close();
}
