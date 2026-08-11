class Node : 
    def __init__(self, data, _children=(), _op='', label=''):
        self.data = data
        self._prev = set(_children)
        self._op = _op
        self.label = label
        self.grad = 0.0
        self._backward = lambda: None

    def backward(self):
        topo = []
        visited = set(topo)
    
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)

        topo.clear()
        visited.clear()
        build_topo(self)

        self.grad = 1.0
        for node in reversed(topo):
            node._backward()

def __add__(self, other):
    other = other if isinstance(other, Node) else Node(other)

    out = Node(
        self.data + other.data,
        (self, other),
        _op='+'
    )

    def _backward():
        self.grad += out.grad
        other.grad += out.grad

    out._backward = _backward

    return out


def __mul__(self, other):
    other = other if isinstance(other, Node) else Node(other)

    out = Node(
        self.data * other.data,
        (self, other),
        _op='*'
    )

    def _backward():
        self.grad += other.data * out.grad
        other.grad += self.data * out.grad

    out._backward = _backward

    return out

    def __rmul__(self, other):

        return self * other

    def __pow__(self, other):
        assert isinstance(other, (int, float)) 
        out = Node(self.data**other, (self,), f'**{other}')

        def _backward():
            self.grad += (other * self.data**(other-1)) * out.grad
        out._backward = _backward

        return out

    def relu(self):
        out = Node(0 if self.data < 0 else self.data, (self,), 'ReLU')

        def _backward():
            self.grad += (out.data > 0) * out.grad
        out._backward = _backward

        return out


    def __radd__(self, other): 
        return self + other

    def __sub__(self, other): 
        return self + (-other)

    def __rsub__(self, other): 
        return other + (-self)

    def __rmul__(self, other): 
        return self * other

    def __truediv__(self, other): 
        return self * other**-1

    def __rtruediv__(self, other):
        return other * self**-1

    def __repr__(self):
        return f"Node(data={self.data}, op={self._op}, label={self.label})"