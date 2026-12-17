"""Item-item collaborative filtering recommender with popularity fallback and precision@k."""
import math


class Recommender:
    """User-item rating dict -> cosine item similarity CF scores.

    ratings: {user_id: {item_id: rating}}
    """

    def __init__(self, ratings):
        self.ratings = {u: dict(items) for u, items in ratings.items()}
        self._item_users = {}
        for user, items in self.ratings.items():
            for item, value in items.items():
                self._item_users.setdefault(item, {})[user] = value
        self._sim_cache = {}

    def item_similarity(self, a, b):
        """Cosine similarity between item rating vectors; 0 if no shared users."""
        if a == b:
            return 1.0
        key = (a, b) if a < b else (b, a)
        if key in self._sim_cache:
            return self._sim_cache[key]
        ua = self._item_users.get(a, {})
        ub = self._item_users.get(b, {})
        shared = ua.keys() & ub.keys()
        if not shared:
            sim = 0.0
        else:
            dot = sum(ua[u] * ub[u] for u in shared)
            na = math.sqrt(sum(v * v for v in ua.values()))
            nb = math.sqrt(sum(v * v for v in ub.values()))
            sim = dot / (na * nb) if na and nb else 0.0
        self._sim_cache[key] = sim
        return sim

    def popularity(self):
        """{item: (mean_rating, count)} across all users."""
        stats = {}
        for item, users in self._item_users.items():
            total = sum(users.values())
            stats[item] = (total / len(users), len(users))
        return stats

    def _popular_items(self, seen, top_k):
        pop = self.popularity()
        candidates = [i for i in pop if i not in seen]
        candidates.sort(key=lambda i: (-pop[i][0], -pop[i][1], i))
        return candidates[:top_k]

    def recommend(self, user, top_k=5):
        """Return up to top_k unseen item ids.

        Cold-start users (no ratings) get items ranked by popularity.
        Known users get CF: sum(sim(i, j) * rating) / sum(|sim(i, j)|), then popularity fallback
        for items with no similar rated items.
        """
        seen = self.ratings.get(user, {})
        if not seen:
            return self._popular_items(set(), top_k)
        scores = {}
        for item in self._item_users:
            if item in seen:
                continue
            num = 0.0
            den = 0.0
            for rated, value in seen.items():
                sim = self.item_similarity(item, rated)
                if sim != 0.0:
                    num += sim * value
                    den += abs(sim)
            if den:
                scores[item] = num / den
        ranked = sorted(scores, key=lambda i: (-scores[i], i))
        result = ranked[:top_k]
        if len(result) < top_k:
            used = set(result) | set(seen)
            result.extend(self._popular_items(used, top_k - len(result)))
        return result


def precision_at_k(predictions, truth, k):
    """Mean precision@k over users with non-empty truth.

    predictions/truth: {user_id: ordered item ids}.
    """
    total = 0.0
    users = 0
    for user, relevant in truth.items():
        relevant = set(relevant)
        if not relevant:
            continue
        top = list(predictions.get(user, []))[:k]
        hits = sum(1 for item in top if item in relevant)
        total += hits / k
        users += 1
    return total / users if users else 0.0
