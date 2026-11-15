import { Link } from "react-router-dom";

import { EmptyState } from "../components/ui";

export function NotFoundPage() {
  return (
    <div className="page">
      <EmptyState
        title="Page not found"
        description="That page does not exist in this local InkClone instance."
        action={
          <Link className="button button--primary" to="/">
            Back to the studio
          </Link>
        }
      />
    </div>
  );
}
