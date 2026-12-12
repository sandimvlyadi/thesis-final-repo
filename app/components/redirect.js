// Sends the browser to another address of this site (st.components.v2). data = {url}. Draws nothing.
export default function (component) {
  const url = component.data && component.data.url;
  if (url) window.location.assign(url);
}
