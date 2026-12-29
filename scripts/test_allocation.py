import unittest
from itertools import product
from allocation import choose


class Allocation(unittest.TestCase):
    def test_exact(self):
        sizes={"a":16,"b":8,"c":8,"d":32}
        risks={"a":{4:5,5:4,6:0},"b":{4:1,5:.75,6:.5},
               "c":{4:1,5:.6,6:.2},"d":{4:11,5:3,6:2}}
        layout=choose(sizes,risks)
        budget=5*sum(sizes.values())
        self.assertEqual(sum(sizes[k]*layout[k] for k in sizes),budget)
        feasible=[sum(risks[k][b] for k,b in zip(sizes,bits)) for bits in product([4,5,6],repeat=4)
                  if sum(b*n for b,n in zip(bits,sizes.values()))==budget]
        self.assertAlmostEqual(sum(risks[k][b] for k,b in layout.items()),min(feasible))

    def test_invalid_budget(self):
        with self.assertRaises(ValueError):
            choose(dict(a=7),dict(a={4:1,5:0,6:-1}))


if __name__=="__main__":
    unittest.main()
