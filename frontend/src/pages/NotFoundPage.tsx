import { Link } from "react-router-dom";

export default function NotFoundPage() {
  return (
    <section>
      <h1>Page not found</h1>
      <p>
        This route does not exist in the app. <Link to="/">Back to the start</Link>.
      </p>
    </section>
  );
}
