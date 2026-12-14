// @ts-check
import fs from 'node:fs';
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

function getText(node) {
  if (!node) return '';
  if (node.type === 'text') return node.value || '';
  if (!Array.isArray(node.children)) return '';
  return node.children.map(getText).join('');
}

function getHeaderLabels(tableNode) {
  const thead = (tableNode.children || []).find(
    (c) => c && c.type === 'element' && c.tagName === 'thead'
  );
  if (!thead) return [];
  const headerRow = (thead.children || []).find(
    (c) => c && c.type === 'element' && c.tagName === 'tr'
  );
  if (!headerRow) return [];
  return (headerRow.children || [])
    .filter((c) => c && c.type === 'element' && c.tagName === 'th')
    .map((th) => getText(th).trim().toLowerCase());
}

function rehypeWrapTables() {
  function transformChildren(parent) {
    if (!parent || !Array.isArray(parent.children)) return;
    parent.children = parent.children.map((child) => {
      if (!child || child.type !== 'element') return child;
      if (child.tagName === 'table') {
        const props = child.properties || (child.properties = {});
        const classes = Array.isArray(props.className)
          ? [...props.className]
          : typeof props.className === 'string'
            ? props.className.split(/\s+/).filter(Boolean)
            : [];

        const headers = getHeaderLabels(child);
        if (
          headers.length === 3 &&
          (headers[0] === 'argument' || headers[0] === 'parameter') &&
          headers[1] === 'type' &&
          headers[2] === 'description'
        ) {
          classes.push('strata-api-table', 'strata-api-typed-table');
        } else if (headers.length === 2 && headers[1] === 'description') {
          classes.push('strata-api-table');
        }
        if (classes.length > 0) {
          props.className = classes;
        }
        return {
          type: 'element',
          tagName: 'div',
          properties: { className: ['strata-md-table-wrap'] },
          children: [child],
        };
      }
      transformChildren(child);
      return child;
    });
  }

  return function (tree) {
    transformChildren(tree);
  };
}

const referenceDirUrl = new URL('./src/content/docs/reference', import.meta.url);
const apiReferenceSidebarItems = fs.existsSync(referenceDirUrl)
  ? fs
      .readdirSync(referenceDirUrl, { withFileTypes: true })
      .filter((entry) => entry.isDirectory())
      .map((entry) => entry.name)
      .sort((a, b) => a.localeCompare(b))
      .map((mod) => ({
        label: `strata.${mod}`,
        collapsed: true,
        autogenerate: { directory: `reference/${mod}` },
      }))
  : [];

export default defineConfig({
  site: 'https://strata-ml.dev',
  image: {
    service: passthroughImageService(),
  },
  markdown: {
    remarkPlugins: [remarkMath],
    rehypePlugins: [rehypeKatex, rehypeWrapTables],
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
      components: {
        SocialIcons: './src/components/SocialIcons.astro',
      },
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
        apiReferenceSidebarItems.length > 0
          ? {
              label: 'API Reference',
              collapsed: false,
              items: apiReferenceSidebarItems,
            }
          : {
              label: 'API Reference',
              collapsed: false,
              autogenerate: { directory: 'reference', collapsed: true },
            },
      ],
    }),
  ],
});
