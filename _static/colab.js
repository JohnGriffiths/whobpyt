// Add "Open in Colab" buttons to sphinx-gallery example pages.
//
// sphinx-gallery has no Colab option, but it already publishes every
// example as a notebook on the gh-pages branch for Binder. The Binder badge
// link says where (owner, repo, branch, notebook path), so we build the
// Colab link from it: colab.research.google.com/github/<owner>/<repo>/blob/
// <branch>/<path>. Each notebook's first cell installs whobpyt when it is
// running in Colab (see first_notebook_cell in conf.py).
document.addEventListener("DOMContentLoaded", function () {
  var binder = document.querySelector(".binder-badge a[href*='mybinder.org']");
  if (!binder) return;
  var m = binder.href.match(
    /\/v2\/gh\/([^/]+)\/([^/]+)\/([^?]+)\?.*(notebooks\/[^&]+\.ipynb)/
  );
  if (!m) return;
  var colabUrl = "https://colab.research.google.com/github/" + m[1] + "/" +
    m[2] + "/blob/" + m[3] + "/" + m[4];
  var badge = "https://colab.research.google.com/assets/colab-badge.svg";

  function makeLink(cls) {
    var a = document.createElement("a");
    a.href = colabUrl;
    a.target = "_blank";
    a.rel = "noopener";
    a.className = "colab-badge-link " + cls;
    a.title = "Run this example in Google Colab";
    var img = document.createElement("img");
    img.src = badge;
    img.alt = "Open in Colab";
    a.appendChild(img);
    return a;
  }

  // Beside the Binder badge in the download box at the bottom of the page.
  binder.parentNode.insertBefore(makeLink("colab-bottom"), binder.nextSibling);

  // And a prominent button under the page title.
  var h1 = document.querySelector("article h1, .bd-article h1, h1");
  if (h1) {
    var bar = document.createElement("div");
    bar.className = "colab-launch-bar";
    bar.appendChild(makeLink("colab-top"));
    var b2 = binder.cloneNode(true);
    b2.className = "binder-top";
    bar.appendChild(b2);
    h1.parentNode.insertBefore(bar, h1.nextSibling);
  }
});
