// @ts-check
import { defineConfig, passthroughImageService } from 'astro/config';
import starlight from '@astrojs/starlight';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';

const legacyHashRedirectScript = `(function () {
  var hash = window.location.hash;
  if (!hash) return;
  var raw = hash.slice(1);
  if (!/^(tutorials|how_to|how-to|explanation|reference)\\//.test(raw)) return;
  var parts = raw.split('#');
  var docPath = parts[0]
    .replace(/^how_to\\//, 'how-to/')
    .replace(/\\/index$/, '')
    .toLowerCase();
  var anchor = parts[1] ? '#' + parts[1] : '';
  window.location.replace('/' + docPath + '/' + anchor);
})();`;

export default defineConfig({
  site: 'https://strata-ml.dev',
  image: {
    service: passthroughImageService(),
  },
  markdown: {
    remarkPlugins: [remarkMath],
    rehypePlugins: [rehypeKatex],
    shikiConfig: {
      langAlias: {
        mojo: 'python',
      },
    },
  },
  integrations: [
    starlight({
      title: 'Strata',
      description:
        'Strata is a native Mojo machine learning library providing SIMD-accelerated linear models, SVMs, ensembles, clustering, and preprocessing with scikit-learn compatible APIs.',
      logo: {
        src: './src/assets/favicon.png',
        alt: 'Strata',
      },
      favicon: '/assets/favicon.png',
      social: [
        {
          icon: 'github',
          label: 'GitHub',
          href: 'https://github.com/ethqnol/strata-mojo',
        },
      ],
      editLink: {
        baseUrl: 'https://github.com/ethqnol/strata-mojo/edit/main/website/',
      },
      customCss: ['katex/dist/katex.min.css', './src/styles/custom.css'],
      expressiveCode: {
        defaultProps: {
          wrap: true,
        },
      },
      head: [
        {
          tag: 'link',
          attrs: { rel: 'preconnect', href: 'https://fonts.googleapis.com' },
        },
        {
          tag: 'link',
          attrs: {
            rel: 'preconnect',
            href: 'https://fonts.gstatic.com',
            crossorigin: true,
          },
        },
        {
          tag: 'link',
          attrs: {
            rel: 'stylesheet',
            href: 'https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:ital,wght@0,400;0,500;0,600;1,400&display=swap',
          },
        },
        {
          tag: 'meta',
          attrs: {
            property: 'og:image',
            content: 'https://strata-ml.dev/assets/strata.jpg',
          },
        },
        {
          tag: 'meta',
          attrs: { property: 'og:image:width', content: '1024' },
        },
        {
          tag: 'meta',
          attrs: { property: 'og:image:height', content: '559' },
        },
        {
          tag: 'meta',
          attrs: {
            name: 'twitter:image',
            content: 'https://strata-ml.dev/assets/strata.jpg',
          },
        },
        {
          tag: 'script',
          content: legacyHashRedirectScript,
        },
      ],
      sidebar: [
        {
          label: 'Tutorials',
          autogenerate: { directory: 'tutorials' },
        },
        {
          label: 'How-To Guides',
          autogenerate: { directory: 'how-to' },
        },
        {
          label: 'Concepts',
          autogenerate: { directory: 'explanation' },
        },
        {
          label: 'API Reference',
          collapsed: false,
          autogenerate: { directory: 'reference', collapsed: true },
        },
      ],
    }),
  ],
});
