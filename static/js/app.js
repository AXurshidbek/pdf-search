// Small enhancements for the upload form and delete confirmation.
// Listeners are attached to `document` because htmx replaces these elements
// after every request.

function describeSelection(input) {
  const label = input.form.querySelector("[data-selected-files]");
  const count = input.files.length;
  if (count === 0) {
    label.textContent = "Fayl tanlanmagan";
  } else if (count === 1) {
    label.textContent = `Tanlandi: ${input.files[0].name}`;
  } else {
    label.textContent = `${count} ta fayl tanlandi`;
  }
  label.classList.toggle("has-files", count > 0);
}

document.addEventListener("change", (event) => {
  if (event.target.id === "upload-file") {
    describeSelection(event.target);
  }
});

// Drag and drop: dropped files go into the hidden file input. Dropping
// anywhere else on the page is ignored so the browser does not open the PDF.
document.addEventListener("dragover", (event) => {
  event.preventDefault();
  event.target.closest("[data-dropzone]")?.classList.add("is-dragover");
});

document.addEventListener("dragleave", (event) => {
  event.target.closest("[data-dropzone]")?.classList.remove("is-dragover");
});

document.addEventListener("drop", (event) => {
  event.preventDefault();
  const zone = event.target.closest("[data-dropzone]");
  if (!zone) {
    return;
  }
  zone.classList.remove("is-dragover");
  const input = document.getElementById("upload-file");
  input.files = event.dataTransfer.files;
  describeSelection(input);
});

// Upload progress bar, driven by htmx's XHR progress events.
document.addEventListener("htmx:xhr:progress", (event) => {
  const progress = event.target.querySelector?.(".upload-progress");
  if (progress && event.detail.lengthComputable) {
    progress.value = Math.round((event.detail.loaded / event.detail.total) * 100);
  }
});

// "Bekor qilish" closes the inline delete confirmation.
document.addEventListener("click", (event) => {
  const button = event.target.closest("[data-close-details]");
  if (button) {
    button.closest("details").open = false;
  }
});
