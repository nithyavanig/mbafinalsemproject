import numpy as np


class HierarchicalPredictor:

    @staticmethod
    def weighted_vote(labels, similarities):

        scores = {}

        for label, similarity in zip(labels, similarities):

            weight = max(float(similarity), 0.0)

            scores[label] = scores.get(label, 0.0) + weight

        if not scores:
            return None

        return sorted(
            scores.items(),
            key=lambda item: (-item[1], str(item[0]))
        )[0][0]

    def predict(
        self,
        train_df,
        similarities,
        top_k=5
    ):

        if len(train_df) != len(similarities):
            raise ValueError(
                "Similarity count must match training records"
            )

        if top_k < 1:
            raise ValueError("top_k must be positive")

        similarities = np.asarray(similarities)

        top_indices = np.argsort(similarities)[::-1][:top_k]

        neighbors = train_df.iloc[top_indices]

        top_scores = similarities[top_indices]

        domain = self.weighted_vote(
            neighbors["domain"].tolist(),
            top_scores
        )

        # Restrict subdomain prediction to the
        # predicted domain.

        domain_mask = (
            train_df["domain"] == domain
        ).to_numpy()

        domain_indices = np.flatnonzero(domain_mask)

        if len(domain_indices) == 0:
            return {
                "domain": domain,
                "sub_domain": None,
                "risk_tier": None
            }

        ranked_domain_indices = domain_indices[
            np.argsort(similarities[domain_indices])[::-1]
        ][:top_k]

        domain_neighbors = train_df.iloc[
            ranked_domain_indices
        ]

        domain_scores = similarities[
            ranked_domain_indices
        ]

        subdomain = self.weighted_vote(
            domain_neighbors["sub_domain"].tolist(),
            domain_scores
        )

        risk_tier = self.weighted_vote(
            domain_neighbors["risk_tier"].tolist(),
            domain_scores
        )

        return {
            "domain": domain,
            "sub_domain": subdomain,
            "risk_tier": risk_tier
        }