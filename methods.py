import math
import ast
import operator

# Only mathematical expressions are accepted; no unrestricted eval.
def equation(text):
    tree = ast.parse(text.replace('^', '**'), mode='eval').body
    ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow}
    funcs = {k: getattr(math,k) for k in ('sin','cos','tan','exp','log','log10','sqrt')}
    funcs['abs'] = abs
    def run(node,x):
        if isinstance(node,ast.Constant) and type(node.value) in (int,float): return float(node.value)
        if isinstance(node,ast.Name) and node.id in ('x','pi','e'): return {'x':x,'pi':math.pi,'e':math.e}[node.id]
        if isinstance(node,ast.BinOp) and type(node.op) in ops: return ops[type(node.op)](run(node.left,x),run(node.right,x))
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.UAdd,ast.USub)): return (-1 if isinstance(node.op,ast.USub) else 1)*run(node.operand,x)
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in funcs and len(node.args)==1 and not node.keywords: return funcs[node.func.id](run(node.args[0],x))
        raise ValueError('Use x, numbers and supported mathematical functions only.')
    def f(x):
        y=float(run(tree,float(x)))
        if not math.isfinite(y): raise ValueError('Non-finite function value.')
        return y
    return f

def roots(method,f,a,b,tol,n,delta=.01,df=None):
    rows=[]
    if method=='Bisection':
        if a>=b: raise ValueError('Lower bound must be smaller than upper bound.')
        if f(a)*f(b)>0: raise ValueError('The interval must bracket a root (opposite signs).')
    for i in range(1,n+1):
        if method=='Bisection':
            c=a if f(a)==0 else b if f(b)==0 else (a+b)/2
            error=(b-a)/2
            if f(a)*f(c)<0: b=c
            else: a=c
        elif method=='Secant':
            if abs(f(b))<=tol: c=b
            else:
                den=f(b)-f(a)
                if den==0: raise ValueError('Zero denominator in Secant.')
                c=b-f(b)*(b-a)/den
            error=abs(c-b); a,b=b,c
        elif method=='Modified Secant':
            if abs(f(a))<=tol: c=a
            else:
                h=delta*a
                den=f(a+h)-f(a)
                if den==0: raise ValueError('Zero denominator: change x0 or delta.')
                c=a-h*f(a)/den
            error=abs(c-a); a=c
        else:
            if abs(f(a))<=tol: c=a
            else:
                d=df(a)
                if d==0: raise ValueError('Derivative is zero.')
                c=a-f(a)/d
            error=abs(c-a); a=c
        residual=abs(f(c))
        rows.append({'Iteration':i,'Root':c,'Error':error,'Residual':residual})
        if residual<=tol and (error<=tol or residual==0): return rows,True
    return rows,False

def system(method,A,b,x,tol,n):
    size=len(b); x=x.copy(); rows=[]
    if any(A[i][i]==0 for i in range(size)): raise ValueError('Diagonal coefficients must not be zero.')
    for k in range(1,n+1):
        old=x.copy()
        for i in range(size):
            source=old if method=='Jacobi' else x
            s=sum(A[i][j]*source[j] for j in range(size) if j!=i)
            x[i]=(b[i]-s)/A[i][i]
        error=max(abs(x[i]-old[i]) for i in range(size))
        residual=max(abs(sum(A[i][j]*x[j] for j in range(size))-b[i]) for i in range(size))
        if not all(math.isfinite(v) for v in x): raise ValueError('Iteration diverged.')
        rows.append({'Iteration':k,**{f'x{i+1}':v for i,v in enumerate(x)},'Error':error,'Residual':residual})
        if error<=tol and residual<=tol: return rows,True
    return rows,False

def linear_regression(x,y,p):
    n=len(x); sx=sum(x); sy=sum(y); sxx=sum(v*v for v in x); sxy=sum(a*b for a,b in zip(x,y))
    den=n*sxx-sx*sx
    if den==0: raise ValueError('X values must not all be identical.')
    a1=(n*sxy-sx*sy)/den; a0=(sy-a1*sx)/n
    return a0,a1,a0+a1*p
