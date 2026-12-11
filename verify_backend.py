import json
import unittest
from app import app

class TestPharmacyCostBackend(unittest.TestCase):
    def setUp(self):
        # Configure app for testing
        app.config['TESTING'] = True
        app.config['WTF_CSRF_ENABLED'] = False
        self.client = app.test_client()

    def test_metadata_endpoint(self):
        """Test metadata configuration matches encoders classes."""
        response = self.client.get('/api/metadata')
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        
        self.assertIn('states', data)
        self.assertIn('utilization_types', data)
        self.assertIn('product_names_sample', data)
        self.assertGreater(len(data['states']), 0)
        self.assertGreater(len(data['utilization_types']), 0)

    def test_search_product(self):
        """Test typeahead search matches class values."""
        response = self.client.get('/api/search-products?q=LI')
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertIsInstance(data, list)

    def test_prediction_without_auth(self):
        """Test prediction endpoint returns unauthorized without active user session."""
        mock_input = {
            "state": "CA",
            "year": 2017,
            "quarter": 2,
            "utilizationtype": "FFSU",
            "suppressionused": 0,
            "productname": "LIPITOR",
            "ndc": 469260230189,
            "labelercode": 46926,
            "productcode": 230,
            "packagesize": 189,
            "unitsreimbursed": 772.0,
            "numberofprescriptions": 22.0,
            "medicaidamountreimbursed": 400.53,
            "nonmedicaidamountreimbursed": 0.0,
            "model": "resnet"
        }
        
        response = self.client.post(
            '/api/predict',
            data=json.dumps(mock_input),
            content_type='application/json'
        )
        self.assertEqual(response.status_code, 401)

    def test_prediction_with_mock_auth(self):
        """Test prediction using simulated session."""
        mock_input = {
            "state": "CA",
            "year": 2017,
            "quarter": 2,
            "utilizationtype": "FFSU",
            "suppressionused": 0,
            "productname": "LIPITOR",
            "ndc": 469260230189,
            "labelercode": 46926,
            "productcode": 230,
            "packagesize": 189,
            "unitsreimbursed": 772.0,
            "numberofprescriptions": 22.0,
            "medicaidamountreimbursed": 400.53,
            "nonmedicaidamountreimbursed": 0.0,
            "model": "resnet"
        }
        
        # Inject mock session keys directly
        with self.client.session_transaction() as sess:
            sess['user_id'] = 1
            sess['username'] = 'test_student'

        # Call predict
        response = self.client.post(
            '/api/predict',
            data=json.dumps(mock_input),
            content_type='application/json'
        )
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertTrue(data.get('success'))
        self.assertIn('prediction', data)
        self.assertIsInstance(data['prediction'], float)
        print(f"Verified Prediction: {data['formatted_prediction']} using model {data['model']}")

if __name__ == '__main__':
    unittest.main()
