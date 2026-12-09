// Table renderer for a job result. Accepts the parsed shapes the server's result parsers produce:
//   {columns: string[], rows: any[][]}   a table
//   Array<object>                         rows; columns are the keys in first-seen order
//   {key: value, ...}                     key/value table with columns "key" and "value"
// Anything else returns null so the caller can say so and show the JSON instead.

/**
 * @param {unknown} parsedResult
 * @returns {{columns: string[], rows: unknown[][]} | null}
 */
export function normalizeParsedResultToTable(parsedResult) {
  if (parsedResult && typeof parsedResult === 'object' && !Array.isArray(parsedResult)) {
    const candidate = /** @type {{columns?: unknown, rows?: unknown}} */ (parsedResult);
    if (Array.isArray(candidate.columns) && Array.isArray(candidate.rows)) {
      return { columns: candidate.columns.map(String), rows: candidate.rows.map((row) => (Array.isArray(row) ? row : [row])) };
    }
    return {
      columns: ['key', 'value'],
      rows: Object.entries(parsedResult).map(([key, value]) => [key, value]),
    };
  }
  if (Array.isArray(parsedResult) && parsedResult.every((row) => row && typeof row === 'object' && !Array.isArray(row))) {
    /** @type {string[]} */
    const columnNames = [];
    for (const row of parsedResult) {
      for (const key of Object.keys(row)) {
        if (!columnNames.includes(key)) columnNames.push(key);
      }
    }
    return { columns: columnNames, rows: parsedResult.map((row) => columnNames.map((name) => row[name])) };
  }
  return null;
}

/**
 * Cell text. Missing values are written as "null" rather than blank, so an absent value is never mistaken for zero or empty.
 * @param {unknown} value
 * @returns {string}
 */
function cellTextForValue(value) {
  if (value === null || value === undefined) return 'null';
  if (typeof value === 'object') return JSON.stringify(value);
  return String(value);
}

/**
 * @param {HTMLElement} container
 * @param {{columns: string[], rows: unknown[][], caption: string}} table
 */
export function renderResultTable(container, table) {
  container.replaceChildren();
  const scrollRegion = document.createElement('div');
  scrollRegion.className = 'result-table-wrap';
  scrollRegion.tabIndex = 0;
  scrollRegion.setAttribute('role', 'region');
  scrollRegion.setAttribute('aria-label', table.caption);

  const tableElement = document.createElement('table');
  const captionElement = document.createElement('caption');
  captionElement.textContent = table.caption;
  const headRow = document.createElement('tr');
  for (const columnName of table.columns) {
    const headerCell = document.createElement('th');
    headerCell.scope = 'col';
    headerCell.textContent = columnName;
    headRow.append(headerCell);
  }
  const head = document.createElement('thead');
  head.append(headRow);
  const body = document.createElement('tbody');
  for (const row of table.rows) {
    const bodyRow = document.createElement('tr');
    row.forEach((value) => {
      const cell = document.createElement('td');
      cell.textContent = cellTextForValue(value);
      bodyRow.append(cell);
    });
    body.append(bodyRow);
  }
  tableElement.append(captionElement, head, body);
  scrollRegion.append(tableElement);
  container.append(scrollRegion);
}
