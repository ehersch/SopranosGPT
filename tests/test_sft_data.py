import unittest
from data.build_sft import exchanges

class SFTDataTests(unittest.TestCase):
    def test_does_not_cross_unmarked_lines(self):
        groups=list(exchanges('- Hello.\n- Hi.\nUnmarked scene text\n- Goodbye.\n- Bye.'))
        self.assertEqual([[t['text'] for t in g] for g in groups],[['Hello.','Hi.'],['Goodbye.','Bye.']])

    def test_inline_markers_and_incomplete_turn(self):
        groups=list(exchanges('- Hello. - Hi.\nAn unmarked line\n- I was-\n- Alone.'))
        self.assertEqual(len(groups),1)
        self.assertEqual([t['text'] for t in groups[0]],['Hello.','Hi.'])

if __name__=='__main__':unittest.main()
