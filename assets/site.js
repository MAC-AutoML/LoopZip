(() => {
  const prefersReduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (!prefersReduced) {
    document.documentElement.classList.add('js-anim');
  }

  // Reading progress & active nav spy
  const progressBar = document.getElementById('progress-bar');
  const navLinks = Array.from(document.querySelectorAll('.navlinks a[href^="#"]'));
  const sections = navLinks.map(link => document.querySelector(link.getAttribute('href'))).filter(Boolean);

  const onScroll = () => {
    const doc = document.documentElement;
    const max = doc.scrollHeight - doc.clientHeight;
    if (progressBar && max > 0) {
      progressBar.style.width = `${Math.min(100, (window.scrollY / max) * 100)}%`;
    }
    const pos = window.scrollY + 140;
    let current = sections[0];
    for (const sec of sections) {
      if (sec.offsetTop <= pos) current = sec;
    }
    navLinks.forEach(link => {
      link.classList.toggle('active', current && link.getAttribute('href') === `#${current.id}`);
    });
  };
  window.addEventListener('scroll', onScroll, { passive: true });
  onScroll();

  // Scroll reveal
  const reveals = Array.from(document.querySelectorAll('.reveal'));
  const checkReveals = () => {
    const thresholdY = window.innerHeight + 80;
    reveals.forEach(el => {
      if (!el.classList.contains('is-visible') && el.getBoundingClientRect().top <= thresholdY) {
        el.classList.add('is-visible');
      }
    });
  };
  if ('IntersectionObserver' in window && !prefersReduced) {
    const io = new IntersectionObserver(entries => {
      entries.forEach(entry => {
        if (entry.isIntersecting) {
          entry.target.classList.add('is-visible');
          io.unobserve(entry.target);
        }
      });
    }, { threshold: 0.01, rootMargin: '0px 0px 80px 0px' });
    reveals.forEach(el => io.observe(el));
    window.addEventListener('scroll', checkReveals, { passive: true });
    checkReveals();
  } else {
    reveals.forEach(el => el.classList.add('is-visible'));
  }

  // Highlight best compressed value per column in detailed benchmark tables
  document.querySelectorAll('table.highlight-cols').forEach(table => {
    const rows = Array.from(table.querySelectorAll('tbody tr:not(.ref-row)'));
    if (!rows.length) return;
    const cols = rows[0].querySelectorAll('td').length;
    for (let c = 0; c < cols; c++) {
      let maxVal = -Infinity;
      const cells = rows.map(r => r.querySelectorAll('td')[c]).filter(Boolean);
      cells.forEach(cell => {
        const val = parseFloat(cell.textContent);
        if (!Number.isNaN(val) && val > maxVal) maxVal = val;
      });
      cells.forEach(cell => {
        if (parseFloat(cell.textContent) === maxVal) cell.classList.add('col-best');
      });
    }
  });

  // Detailed benchmark tabs
  const tablist = document.querySelector('.bench-tabs');
  if (tablist) {
    const tabs = Array.from(tablist.querySelectorAll('[role="tab"]'));
    const panels = tabs.map(tab => document.getElementById(tab.getAttribute('aria-controls')));
    const select = (idx, focus = false) => {
      tabs.forEach((tab, i) => {
        const active = i === idx;
        tab.setAttribute('aria-selected', String(active));
        tab.tabIndex = active ? 0 : -1;
        if (panels[i]) panels[i].hidden = !active;
      });
      if (focus) tabs[idx].focus();
    };
    tablist.addEventListener('click', e => {
      const tab = e.target.closest('[role="tab"]');
      if (tab) select(tabs.indexOf(tab));
    });
    tablist.addEventListener('keydown', e => {
      const idx = tabs.indexOf(document.activeElement);
      if (idx < 0) return;
      const moves = {
        ArrowLeft: (idx + tabs.length - 1) % tabs.length,
        ArrowRight: (idx + 1) % tabs.length,
        Home: 0,
        End: tabs.length - 1,
      };
      if (!(e.key in moves)) return;
      e.preventDefault();
      select(moves[e.key], true);
    });
    select(0);
  }

  // BibTeX copy
  const copyButton = document.getElementById('copy-citation');
  const citation = document.getElementById('bibtex');
  if (copyButton && citation) {
    copyButton.hidden = false;
    const span = copyButton.querySelector('span');
    let timer;
    copyButton.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(citation.textContent.trim());
        if (span) span.textContent = 'Copied ✓';
        copyButton.classList.add('copied');
        clearTimeout(timer);
        timer = setTimeout(() => {
          if (span) span.textContent = 'Copy BibTeX';
          copyButton.classList.remove('copied');
        }, 1800);
      } catch {
        const range = document.createRange();
        range.selectNodeContents(citation);
        const selection = getSelection();
        selection.removeAllRanges();
        selection.addRange(range);
        if (span) span.textContent = 'Selected';
      }
    });
  }

  // Lightbox
  const lightbox = document.getElementById('lightbox');
  const lightboxImg = document.getElementById('lightbox-img');
  const lightboxCaption = document.getElementById('lightbox-caption');
  const lightboxClose = document.getElementById('lightbox-close');
  if (lightbox && lightboxImg && typeof lightbox.showModal === 'function') {
    document.querySelectorAll('.zoomable').forEach(el => {
      el.addEventListener('click', () => {
        const img = el.querySelector('img');
        if (!img) return;
        lightboxImg.src = img.currentSrc || img.src;
        lightboxImg.alt = img.alt;
        lightboxCaption.textContent = el.dataset.caption || img.alt;
        lightbox.showModal();
      });
    });
    lightboxClose?.addEventListener('click', () => lightbox.close());
    lightbox.addEventListener('click', e => {
      if (e.target === lightbox) lightbox.close();
    });
  }
})();
