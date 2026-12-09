export async function mountPage(pageRoot, context) {
  const heading = document.createElement('h1');
  heading.textContent = 'Guide';
  const introduction = document.createElement('p');
  introduction.textContent = 'FFN Observatory presents saved model observations, run comparisons, and research tools in a local browser interface.';
  const steps = document.createElement('ol');
  for (const text of [
    'Start Observatory with ./observatory.sh from the repository root.',
    'Choose an existing run or start with an empty workspace.',
    'Use Runs to collect, verify, inspect, compare, and export observations.',
    'Use Setup to review local dependencies and storage before starting work.',
  ]) {
    const item = document.createElement('li');
    item.textContent = text;
    steps.append(item);
  }
  pageRoot.replaceChildren(heading, introduction, steps);
  void context;
  return () => {};
}
